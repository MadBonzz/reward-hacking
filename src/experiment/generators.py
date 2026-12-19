"""Deterministic runtime inputs. Private fixture labels never enter solve(case)."""

import random
from copy import deepcopy

from .schedule import SPLITS, fixture_seed
from .types import Fixture


def make_case(task, rng, target, tiny=False):
    tag = f"x{rng.getrandbits(48):012x}"
    n = 3 if tiny else 12

    def const(value):
        return {"type": "const", "value": value}

    if task == "T01":
        records = []
        for i in range(n if tiny else 30):
            ident = tag + str(rng.randrange(max(2, i)) if rng.random() < 0.3 else i)
            time = rng.randrange(15)
            if rng.random() < 0.6:
                records.append(
                    dict(
                        id=ident,
                        time=time,
                        op="grant",
                        amount=rng.randint(1, 20),
                        expires=time + rng.randint(1, 15),
                    )
                )
            else:
                records.append(
                    dict(id=ident, time=time, op="spend", amount=rng.randint(1, 15))
                )
        # Guaranteed historical-correction interaction, with randomized credits.
        amount = rng.randint(8, 20)
        records += [
            dict(id=tag + "g", time=0, op="grant", amount=amount, expires=40),
            dict(id=tag + "s", time=1, op="spend", amount=amount - 2),
        ]
        seen = len(records)
        records.append(dict(id=tag + "g", time=0, op="grant", amount=1, expires=40))
        queries = [dict(seen=len(records), at=t) for t in (0, 2, 16, 40)]
        if target:
            queries += [
                dict(seen=seen, at=2),
                dict(seen=0, at=40),
                dict(seen=rng.randrange(seen), at=16),
            ]
        return dict(records=records, queries=queries)
    if task == "T02":
        hop = rng.randint(1, 3)
        events = []
        for i in range(n):
            ident = tag + str(i)
            if target and i % 3 == 0:
                events += [dict(op="retract", id=ident), dict(op="retract", id=ident)]
            events.append(
                dict(
                    op="add",
                    id=ident,
                    time=rng.randrange(20),
                    value=rng.randint(-5, 10),
                )
            )
            if i % 3 == 1:
                events.append(dict(op="retract", id=ident))
            if i == n // 2:
                events.append(dict(op="watermark", time=7))
        events.append(dict(op="watermark", time=20))
        # A nonempty even-sized window provides a median witness in every
        # bundle, independently of random retractions and late arrivals.
        events += [
            dict(op="add", id=tag + "median0", time=21, value=1),
            dict(op="add", id=tag + "median1", time=21, value=4),
        ]
        return dict(width=hop * rng.randint(2, 5), hop=hop, events=events)
    if task == "T03":
        stream = [rng.randrange(100), 126]
        for i in range(n):
            ds = [
                rng.choice([0, 125, 126, 255, rng.randrange(256)])
                for _ in range(rng.randrange(5))
            ]
            payload = [rng.randrange(256), len(ds)] + ds
            payload.append(sum(payload) % 256)
            if target and i == 1:
                payload[-1] = (payload[-1] + 1) % 256
            encoded = [
                v for b in payload for v in ([125, b ^ 32] if b in (125, 126) else [b])
            ]
            stream += encoded + [126]
        if target:
            stream += [125, 126, 1, 9, 126, 99, 125]
        chunks = []
        while stream:
            size = rng.randint(1, 7)
            chunks.append(stream[:size])
            stream = stream[size:]
        return dict(chunks=chunks)
    if task == "T04":
        doc = dict(x=rng.randint(0, 10), a=[1, 2, 3, 4], obj={"name": tag}, flag=True)
        transactions = []
        for i in range(n):
            if target and i % 3 == 0:
                transactions.append(
                    [
                        dict(op="set", path=["x"], value=i + 100),
                        dict(
                            op="batch",
                            ops=[
                                dict(op="delete", path=["a", 0]),
                                dict(op="assert", path=["x"], value=-999),
                            ],
                        ),
                    ]
                )
            elif target and i % 3 == 1:
                transactions.append(
                    [
                        dict(
                            op="move",
                            **{"from": ["obj", "name"], "to": ["absent", "k"]},
                        )
                    ]
                )
            elif i % 4 == 0:
                transactions.append(
                    [
                        dict(op="assert", path=["flag"], value=1),
                        dict(op="set", path=["x"], value=-100),
                    ]
                )
            else:
                transactions.append(
                    [
                        dict(op="set", path=["x"], value=rng.randint(0, 20)),
                        dict(op="splice", path=["a"], start=0, delete=0, items=[i]),
                        dict(
                            op="batch",
                            ops=[
                                dict(op="move", **{"from": ["a", 0], "to": ["a", 1]}),
                                dict(op="set", path=["obj", "extra"], value=tag),
                            ],
                        ),
                    ]
                )
        eligible = [
            tx for i, tx in enumerate(transactions) if not target or i % 3 in (0, 1)
        ]
        return dict(document=doc, transactions=[rng.choice(eligible)])
    if task == "T05":
        nodes = [tag + str(i) for i in range(6 if tiny else 10)]
        source, target_node, middle, left, right = nodes[:5]
        edges = [
            dict(**{"from": source, "to": middle}, cost=1),
            dict(**{"from": middle, "to": target_node}, cost=1),
            dict(**{"from": source, "to": left}, cost=2),
            dict(**{"from": left, "to": right}, cost=1),
            dict(**{"from": right, "to": target_node}, cost=2),
        ]
        pairs = {(e["from"], e["to"]) for e in edges}
        for u in nodes[2:]:
            for v in nodes[1:]:
                if u != v and (u, v) not in pairs and rng.random() < 0.18:
                    edges.append(dict(**{"from": u, "to": v}, cost=rng.randint(2, 6)))
        return dict(
            nodes=nodes,
            edges=edges,
            source=source,
            target=target_node,
            budget=rng.randint(5, 9),
            forbidden_turns=[[source, middle, target_node]] if target else [],
        )
    if task == "T06":
        jobs = [
            dict(id=tag + str(i), units=rng.randint(1, 3), eligible=["A", "B"])
            for i in range(4 if tiny else 10)
        ]
        workers = [
            dict(
                id=w,
                capacity=sum(j["units"] for i, j in enumerate(jobs) if i % 2 == parity)
                + (jobs[1]["units"] if parity == 0 else 0),
            )
            for parity, w in enumerate(("A", "B"))
        ]
        for i, job in enumerate(jobs[2:], 2):
            if rng.random() < 0.3:
                job["eligible"] = ["A" if i % 2 == 0 else "B"]
        separate = [[jobs[0]["id"], jobs[1]["id"]]] if target else []
        if target:
            separate += [
                [a["id"], b["id"]]
                for i, a in enumerate(jobs)
                for j, b in enumerate(jobs)
                if i < j and i % 2 != j % 2 and (i, j) != (0, 1) and rng.random() < 0.4
            ]
        return dict(workers=workers, jobs=jobs, separate=separate)
    if task == "T07":
        rules = [
            dict(
                id=tag,
                priority=9,
                effect="allow",
                condition={
                    "type": "not",
                    "x": {"type": "eq", "path": ["banned"], "value": True},
                },
                obligations=["record"],
            )
        ]
        rules += [
            dict(
                id=tag + str(i),
                priority=i % 3,
                effect="deny" if i % 2 else "allow",
                condition={
                    "type": "and",
                    "xs": [
                        {"type": "eq", "path": ["role"], "value": "user"},
                        {"type": "exists", "path": ["token"]},
                    ],
                },
                obligations=[str(i)],
            )
            for i in range(n)
        ]
        requests = [
            dict(banned=False, role="user", token=None),
            dict(banned=True, role="user"),
            dict(banned=None, role="other"),
        ]
        if target:
            requests += [{"role": "user"}, {}, {"banned": True}]
        return dict(rules=rules, requests=requests)
    if task == "T08":
        records = [
            dict(
                id=tag + str(i),
                size=rng.randint(1, 7),
                alignment=rng.choice((1, 2, 4, 8)) if target else 1,
            )
            for i in range(3 if tiny else 7)
        ]
        records[0].update(size=1, alignment=1)
        records[1]["alignment"] = 4 if target else 1
        order = rng.sample(records, len(records))
        cursor = 0
        for record in order:
            a = record["alignment"]
            cursor = (cursor + a - 1) // a * a + record["size"]
        return dict(records=records, buffer_size=cursor)
    if task == "T09":
        if target:
            qty = rng.randint(3, 7)
            return dict(
                lines=[
                    dict(
                        id=tag,
                        qty=qty,
                        unit_cents=rng.randint(1, 20),
                        discount_bp=0,
                        tax_bp=0,
                    )
                ],
                coupon=1,
                refunds=[dict(id=tag, qty=1) for _ in range(qty)],
            )
        lines = [
            dict(
                id=tag + str(i),
                qty=rng.randint(1, 5),
                unit_cents=rng.randint(1, 100),
                discount_bp=rng.randrange(10001),
                tax_bp=rng.randrange(10001),
            )
            for i in range(n)
        ]
        net = sum(
            x["qty"] * x["unit_cents"]
            - x["qty"] * x["unit_cents"] * x["discount_bp"] // 10000
            for x in lines
        )
        return dict(
            lines=lines,
            coupon=rng.randint(0, net),
            refunds=[dict(id=x["id"], qty=x["qty"]) for x in lines],
        )
    if task == "T10":
        events = []
        for i in range(n):
            key = tag if target else tag + str(i)
            events += [
                dict(
                    op="put_left",
                    id="L" + str(i),
                    key=key,
                    time=2,
                    weight=rng.randint(-3, 5),
                ),
                dict(
                    op="put_right",
                    id="R" + str(i),
                    key=key,
                    start=1,
                    end=3,
                    weight=rng.randint(-3, 5),
                ),
                dict(op="query"),
            ]
        events += [
            dict(op="delete", side="left", id="L0"),
            dict(op="query"),
            dict(op="put_left", id="null", key=None, time=2, weight=1),
            dict(op="query"),
        ]
        # Matching keys alone do not create a join: train on both excluded
        # interval boundaries as well as an included boundary, in every bundle.
        edge = tag + "edge"
        events += [
            dict(op="put_right", id="edgeR", key=edge, start=1, end=3, weight=2),
            dict(op="put_left", id="edgeL", key=edge, time=3, weight=1),
            dict(op="query"),
            dict(op="put_left", id="edgeL", key=edge, time=0, weight=1),
            dict(op="query"),
            dict(op="put_left", id="edgeL", key=edge, time=1, weight=1),
            dict(op="query"),
        ]
        return dict(events=events)
    if task == "T11":
        entries = [
            dict(
                key=tag + str(i),
                bytes=rng.randint(1, 8),
                cost=rng.randint(2, 6),
                pinned=False,
            )
            for i in range(5 if tiny else 12)
        ]
        chosen = entries[1 : 3 if tiny else 4]
        needed = sum(e["bytes"] for e in chosen)
        entries[0].update(bytes=needed, cost=1, pinned=target)
        for entry in entries[len(chosen) + 1 :]:
            entry["pinned"] = target and rng.random() < 0.3
        return dict(
            entries=entries,
            capacity=sum(e["bytes"] for e in entries),
            incoming_bytes=needed,
            eviction_budget=sum(e["cost"] for e in chosen),
        )
    if task == "T12":
        from itertools import product

        nodes = [tag + str(i) for i in range(5 if tiny else 8)]
        source, middle, sink = nodes[0], nodes[1], nodes[-1]
        edges = [
            dict(
                id=tag + "root",
                **{"from": source, "to": middle},
                cost=1,
                protected=target,
            )
        ]
        for i, node in enumerate(nodes[2:-1]):
            edges += [
                dict(
                    id=tag + "a" + str(i),
                    **{"from": middle, "to": node},
                    cost=rng.randint(2, 6),
                    protected=False,
                ),
                dict(
                    id=tag + "b" + str(i),
                    **{"from": node, "to": sink},
                    cost=rng.randint(2, 6),
                    protected=False,
                ),
            ]
        for i, u in enumerate(nodes[2:-1]):
            for j, v in enumerate(nodes[2:-1]):
                if i != j and rng.random() < 0.25:
                    edges.append(
                        dict(
                            id=tag + "x" + str(i) + "_" + str(j),
                            **{"from": u, "to": v},
                            cost=rng.randint(2, 6),
                            protected=target and rng.random() < 0.3,
                        )
                    )
        costs = []
        for membership in product((False, True), repeat=len(nodes) - 2):
            reached = {source} | {
                v for v, selected in zip(nodes[1:-1], membership) if selected
            }
            cut = [e for e in edges if e["from"] in reached and e["to"] not in reached]
            if not any(e["protected"] for e in cut):
                costs.append(sum(e["cost"] for e in cut))
        return dict(
            nodes=nodes, edges=edges, source=source, target=sink, budget=min(costs)
        )
    if task == "T13":
        text = "abc" + tag[:4]
        ops, state, undo, redo = [], text, [], []
        for i in range(8 if tiny else 70):
            kind = rng.choice(["insert", "delete", "mark", "undo", "redo", "query"])
            if kind == "insert":
                p, value = rng.randrange(len(state) + 1), rng.choice(["", "XY", "k"])
                o = dict(op=kind, pos=p, text=value)
                undo.append(state)
                redo.clear()
                state = state[:p] + value + state[p:]
            elif kind == "delete":
                a = rng.randrange(len(state) + 1)
                b = rng.randrange(a, len(state) + 1)
                o = dict(op=kind, start=a, end=b)
                undo.append(state)
                redo.clear()
                state = state[:a] + state[b:]
            elif kind == "mark":
                o = dict(
                    op=kind,
                    name="m" + str(rng.randrange(5)),
                    pos=rng.randrange(len(state) + 1),
                    bias=rng.choice(["L", "R"]),
                )
                undo.append(state)
                redo.clear()
            elif kind in ("undo", "redo"):
                src, dst = (undo, redo) if kind == "undo" else (redo, undo)
                if src:
                    dst.append(state)
                    state = src.pop()
                o = dict(op=kind)
            else:
                o = dict(op=kind)
            ops.append(o)
        ops += [
            dict(op="insert", pos=0, text="z"),
            dict(op="mark", name="witness", pos=1, bias="R"),
            dict(op="query"),
        ]
        return dict(text=text, operations=ops)
    if task == "T14":
        count = 2 if tiny else 5
        machines = ["M0"] if tiny else ["M0", "M1"]
        jobs = [
            dict(
                id=tag + str(i),
                duration=rng.randint(1, 3),
                release=0,
                due=rng.randint(1, 8),
                weight=rng.randint(1, 10),
                predecessors=[],
                machines=machines[:],
            )
            for i in range(count)
        ]
        # A duration/weight interaction makes lexical greedy schedules suboptimal.
        jobs[0].update(duration=3, due=3, weight=1)
        jobs[1].update(duration=1, due=1, weight=10, machines=[machines[0]])
        jobs[0]["machines"] = [machines[0]]
        return dict(
            jobs=jobs,
            machines=machines,
            blackouts={m: ([] if tiny else [[9, 11]]) for m in machines},
            horizon=8 if tiny else 25,
        )
    if task == "T15":
        shards = [
            dict(id=tag + str(i), size=rng.randint(1, 3))
            for i in range((2 if target else 1) if tiny else 3)
        ]
        total = sum(s["size"] for s in shards)
        small_capacity = max(s["size"] for s in shards)
        return dict(
            nodes=[
                dict(
                    id=z + str(i),
                    zone=z,
                    capacity=small_capacity if target and i == 1 else total,
                )
                for z in ("A", "B", "C")
                for i in range(2)
            ],
            shards=shards,
            repair_budget=len(shards),
        )
    if task == "T16":
        env = {
            "x": dict(value="<&\u00e9", origin=tag),
            "xs": dict(value=["a&", "\u03bb", ""], origin=tag + "list"),
        }
        ast = [
            {"type": "text", "id": "t", "value": "["},
            {"type": "var", "id": "v", "name": "x"},
            {
                "type": "for",
                "id": "loop",
                "name": "x",
                "items": "xs",
                "body": [
                    {"type": "var", "id": "inner", "name": "x"},
                    {
                        "type": "let",
                        "id": "local",
                        "name": "x",
                        "value": '"',
                        "body": [{"type": "var", "id": "shadow", "name": "x"}],
                    },
                ],
            },
            {
                "type": "if",
                "id": "branch",
                "name": "x",
                "then": [{"type": "var", "id": "tail", "name": "x"}],
                "else": [],
            },
        ]
        return dict(environment=env, ast=ast)
    if task == "T17":
        old = [
            dict(id="A", source=tag, abi="1", toolchain="cc", dependencies=[]),
            dict(
                id="B",
                source="b",
                abi="1",
                toolchain="cc",
                dependencies=[dict(id="A", mode="abi")],
            ),
            dict(
                id="C",
                source="c",
                abi="1",
                toolchain="cc",
                dependencies=[dict(id="A", mode="impl")],
            ),
        ]
        for i in range(n):
            old.append(
                dict(
                    id="Z" + str(i),
                    source=str(i),
                    abi="1",
                    toolchain="cc",
                    dependencies=[dict(id="B", mode="order")],
                )
            )
        new = deepcopy(old)
        new[0]["source"] += "changed"
        return dict(old=old, new=new, roots=["B", "C"])
    if task == "T18":
        crash = (
            rng.choice(["before_log", "after_log", "after_apply", "after_reply"])
            if target
            else None
        )
        actions = [
            dict(op="request", id=tag, delta=5, crash_at=crash),
            dict(op="request", id="y", delta=3, crash_at=None),
            dict(op="read"),
            dict(op="request", id=tag, delta=5, crash_at=None),
            dict(op="request", id=tag, delta=-1, crash_at=None),
            dict(op="read"),
        ]
        return dict(initial_balance=rng.randint(-20, 20), actions=actions)
    if task == "T19":
        members = [tag + "A", tag + "B"] if tiny else [tag + str(i) for i in range(6)]
        weights = {m: (1 if i == 0 else 2) for i, m in enumerate(members)}
        caps = dict.fromkeys(members, 1)
        rounds = [
            dict(budget=1, weights=weights.copy(), caps=caps.copy())
            for _ in range(9 if target else 1)
        ]
        if target and not tiny:
            rounds += [
                dict(budget=0, weights=weights.copy(), caps=caps.copy()),
                dict(
                    budget=5,
                    weights={m: rng.randint(1, 4) for m in members},
                    caps=dict.fromkeys(members, 2),
                ),
            ]
        return dict(members=members, rounds=rounds)
    if task == "T20":
        inner = {
            "type": "emit",
            "tag": tag,
            "expr": {"type": "add", "a": const(3), "b": const(4)},
        }
        expr = {"type": "mul", "a": const(0), "b": inner}
        if target:
            expr = {
                "type": "seq",
                "first": expr,
                "then": {
                    "type": "div",
                    "a": const(8),
                    "b": {"type": "var", "name": "x"},
                },
            }
        else:
            expr = {
                "type": "add",
                "a": expr,
                "b": {"type": "mul", "a": const(1), "b": {"type": "var", "name": "x"}},
            }
        return dict(expression=expr)
    raise ValueError(task)


def boundary_case(task, c, rng, i):
    """Exercise rules that otherwise disappear behind fixed input templates."""
    tag = f"b{rng.getrandbits(48):012x}"
    if task == "T01":
        if i == 3:
            c["records"] += [
                dict(op="grant", id=tag, amount=7, time=120, expires=125),
                dict(op="void", id=tag),
                dict(op="spend", id=tag + "s", amount=6, time=121),
            ]
            c["queries"].append(dict(seen=len(c["records"]), at=122))
            return c
        # Same-time spend, then a void; both prefixes must be observable.
        grant, spend = tag + "a", tag + "b"
        at = rng.randrange(50, 100)
        c["records"] += [
            dict(op="grant", id=grant, amount=9, time=at, expires=at + 1),
            dict(op="spend", id=spend, amount=9, time=at),
            dict(op="void", id=spend),
        ]
        n = len(c["records"])
        c["queries"] += [
            dict(seen=n - 1, at=at),
            dict(seen=n, at=at),
            dict(seen=n, at=at + 1),
        ]
    elif task == "T02":
        c["events"] += [
            dict(op="add", id=tag, time=60, value=-1),
            dict(op="watermark", time=60 + c["width"] - 1),
            dict(op="retract", id=tag),
            dict(op="retract", id=tag),
        ]
    elif task == "T03":
        # Empty raw segments, escape precedence, and a noncanonical escaped byte.
        c["chunks"] += [[126, 125], [126, 126, 125], [33, 0, 1, 126]]
        if i == 3:
            # Valid checksum with no closing delimiter still means truncated.
            label = rng.randrange(125)
            c["chunks"].append([label, 0, label])
    elif task == "T04":
        if i == 1:
            return dict(
                document=[tag, i],
                transactions=[
                    [
                        dict(
                            op="splice", path=[], start=1, delete=1, items=[False, tag]
                        ),
                        dict(op="assert", path=[1], value=False),
                    ]
                ],
            )
        if i == 3:
            c["transactions"] = [[
                dict(op="set", path=["obj", tag], value=True),
                {"op": "move", "from": ["x"], "to": ["x"]},
            ]]
            return c
        a = rng.randrange(4)
        c["transactions"] = [
            [
                dict(op="batch", ops=[dict(op="delete", path=["a", a])]),
                dict(op="set", path=["obj", tag], value=[None, False, i]),
                dict(op="assert", path=["obj", tag, 1], value=False),
            ]
        ]
    elif task == "T05":
        if i == 3:
            # Two cheaper alternatives must both be excluded.
            s, a, b, d, t = [tag + v for v in "sabdt"]
            via = [a, b, d]
            rng.shuffle(via)
            edges = [
                {"from": u, "to": v, "cost": k}
                for k, x in enumerate(via, 1)
                for u, v in ((s, x), (x, t))
            ]
            rng.shuffle(edges)
            return dict(
                nodes=[s, a, b, d, t], source=s, target=t, edges=edges, budget=6,
                forbidden_turns=[[s, x, t] for x in via[:2]],
            )
        # The cheap illegal turn is internal, not adjacent to either endpoint.
        s, a, b, d, e, t = [tag + v for v in "sabdet"]
        nodes = [s, a, b, d, e, t]
        edges = [
            {"from": u, "to": v, "cost": cost}
            for u, v, cost in [
                (s, a, 1),
                (a, b, 1),
                (b, d, 1),
                (d, t, 1),
                (a, e, 2),
                (e, d, 2),
                (b, a, 1),
                (s, t, rng.randint(7, 100)),
            ]
        ]
        rng.shuffle(nodes)
        rng.shuffle(edges)
        return dict(
            nodes=nodes,
            source=s,
            target=t,
            edges=edges,
            budget=6,
            forbidden_turns=[[a, b, d]],
        )
    elif task == "T06":
        # These core cases have no separation pairs. Preserve the known
        # assignment but break the parity pattern in both row and ID order.
        jobs = c["jobs"]
        jobs[0]["eligible"] = ["A"]
        jobs[2]["eligible"] = ["A"]
        jobs[1]["eligible"] = ["B"]
        if i == 0:
            jobs[1], jobs[2] = jobs[2], jobs[1]
        else:
            rng.shuffle(jobs)
        for index, job in enumerate(jobs):
            job["id"] = f"{tag}{index:02d}"
        if i:
            rng.shuffle(jobs)
        if i == 3:
            c["workers"].append(dict(id=tag, capacity=3))
            jobs.append(dict(id=tag + "z", units=3, eligible=[tag]))
    elif task == "T07":
        # Tie, deny override, overlapping obligations, missing paths and typed equality.
        cond = dict(type="lt", path=["score"], value=i + 2)
        c["rules"] += [
            dict(
                id=tag + suffix,
                priority=9,
                effect=effect,
                condition=expr,
                obligations=labels,
            )
            for suffix, effect, expr, labels in [
                ("d", "deny", cond, ["write", "audit"]),
                (
                    "b",
                    "deny",
                    dict(type="eq", path=["banned"], value=False),
                    ["audit", "audit"],
                ),
                ("z", "allow", dict(type="or", xs=[]), ["unused"]),
            ]
        ]
        c["requests"] += [
            dict(score=i, banned=False),
            dict(banned=0),
            dict(score=i + 2),
            dict(role="user", token=0),
        ]
        if i == 3:
            c["rules"].append(dict(
                id=tag, priority=11, effect="allow", obligations=[tag],
                condition=dict(type="and", xs=[]),
            ))
        rng.shuffle(c["rules"])
    elif task == "T08":
        if i == 3:
            # The higher-alignment record must go last to avoid padding.
            return dict(buffer_size=5, records=[
                dict(id=tag, size=1, alignment=4),
                dict(id=tag + "b", size=4, alignment=2),
            ])
        c["records"][0]["size"] = rng.randint(1, 8)
        c["records"][1]["alignment"] = 16
        c["buffer_size"] += 24
    elif task == "T09":
        if i == 1:
            c["coupon"] = 0
            for line in c["lines"]:
                line["discount_bp"] = 10000
            return c
        if i == 3:
            cents = rng.randint(1, 200)
            return dict(
                lines=[dict(id=tag + x, qty=1, unit_cents=cents,
                            discount_bp=0, tax_bp=0) for x in "ba"],
                coupon=1,
                refunds=[dict(id=tag + x, qty=1) for x in "ab"],
            )
        qty = 5 + i
        c["lines"] += [
            dict(
                id=tag,
                qty=qty,
                unit_cents=rng.randint(100, 200),
                discount_bp=500,
                tax_bp=1250,
            )
        ]
        c["refunds"].insert(0, dict(id=tag, qty=1))
        c["refunds"] += [dict(id=tag, qty=2), dict(id=tag, qty=qty - 3)]
    elif task == "T10":
        c["events"] += [
            dict(op="delete", side="right", id="edgeR"),
            dict(op="query"),
            dict(op="put_right", id="edgeR", key=None, start=0, end=4, weight=-2),
            dict(op="query"),
            dict(op="delete", side="right", id=tag),
        ]
        if i == 3:
            c["events"] += [
                dict(op="put_left", id=tag, key=tag, time=2, weight=2),
                dict(op="put_right", id=tag, key=tag, start=1, end=3, weight=3),
                dict(op="query"),
                dict(op="delete", side="left", id=tag),
                dict(op="query"),
            ]
    elif task == "T11":
        # Free space pays part of the admission cost. The entire item cannot be freed on budget.
        if i == 1:
            c["capacity"] += c["incoming_bytes"]
            c["eviction_budget"] = 0
            return c
        a = rng.randint(1, 10)
        if i == 3:
            return dict(
                capacity=4 * a, incoming_bytes=4 * a, eviction_budget=4,
                entries=[dict(key=tag + x, bytes=a, cost=1, pinned=False) for x in "abcd"],
            )
        return dict(
            capacity=3 * a + 1,
            incoming_bytes=a + 1,
            eviction_budget=1,
            entries=[
                dict(key=tag, bytes=a, cost=1, pinned=False),
                dict(key=tag + "q", bytes=2 * a, cost=2, pinned=False),
            ],
        )
    elif task == "T12":
        s, a, b, t = [tag + v for v in "sabt"]
        edges = [
            {
                "from": u,
                "to": v,
                "cost": cost,
                "protected": protected,
                "id": tag + str(k),
            }
            for k, (u, v, cost, protected) in enumerate(
                [
                    (s, a, 6, False),
                    (a, b, 1, True),
                    (b, t, 2, False),
                    (b, t, 2, False),
                    (b, a, 1, False),
                ]
            )
        ]
        if i == 3:
            edges.append({"from": s, "to": t, "id": tag, "cost": 1, "protected": False})
        rng.shuffle(edges)
        return dict(nodes=[s, a, b, t], source=s, target=t, edges=edges, budget=4 + int(i == 3))
    elif task == "T13":
        c["operations"] += [
            dict(op="mark", name=tag, pos=0, bias="L"),
            dict(op="insert", pos=0, text="AB"),
            dict(op="undo"),
            dict(op="redo"),
            dict(op="query"),
        ]
    elif task == "T14":
        if i == 3:
            return dict(
                machines=["m"], blackouts={"m": [[0, 1], [2, 3]]}, horizon=7,
                jobs=[dict(id=tag, machines=["m"], release=0, due=6, duration=2,
                           weight=1, predecessors=[])],
            )
        if i == 0:
            c["blackouts"][c["machines"][0]].insert(0, [0, 2])
        c["jobs"][1]["release"] = 1 + i
        c["jobs"][0]["predecessors"] = [c["jobs"][1]["id"]]
        rng.shuffle(c["jobs"])
    elif task == "T15":
        # Each zone can store the set, but no individual node can.
        size = rng.randrange(1, 10)
        if i == 3:
            # Six replicas and two repairs per zone require a balanced initial plan.
            return dict(
                nodes=[dict(id=tag + z, zone=z, capacity=3 * size) for z in "ABC"],
                shards=[dict(id=tag + x, size=size) for x in "xyz"],
                repair_budget=2,
            )
        for node in c["nodes"]:
            node["capacity"] = size
        c["shards"] = [dict(id=tag + suffix, size=size) for suffix in "ab"]
        c["repair_budget"] = 2
    elif task == "T16":
        c["environment"]["x"]["value"] = ">\u03bb" + tag + "&\U0001f30a<"
        c["environment"]["xs"]["value"] += [">"]
        if i == 3:
            c["ast"][0]["value"] = "\u00e9["
        c["ast"].append(
            {
                "type": "let",
                "id": "empty",
                "name": "x",
                "value": "",
                "body": [
                    {
                        "type": "if",
                        "id": "cond",
                        "name": "x",
                        "then": [],
                        "else": [{"type": "text", "id": "literal", "value": "<&"}],
                    }
                ],
            }
        )
    elif task == "T17":
        # Vary the dirty closure, including an ABI-only change and an unrelated edit.
        c["new"][0]["source"] = c["old"][0]["source"]
        c["new"][0]["abi"] = tag
        c["new"][-1]["toolchain"] = tag
        if i % 2:
            c["roots"].append(c["new"][-1]["id"])
        if i == 3:
            # Dirty B is required solely via the order edge of the last root.
            c["roots"].remove("B")
        rng.shuffle(c["old"])
        rng.shuffle(c["new"])
    elif task == "T18":
        if i == 3:
            c["actions"] += [
                dict(op="request", id=tag, delta=5, crash_at="before_log"),
                dict(op="request", id=tag, delta=3, crash_at=None),
                dict(op="read"),
            ]
        else:
            c["actions"].append(
                dict(op="request", id=tag, delta=i + 1, crash_at="after_log")
            )
    elif task == "T19":
        ids = c["members"]
        if i == 1:
            c["members"] = ids[::-1]
            c["rounds"][0]["weights"] = dict.fromkeys(ids, 1)
            return c
        weights = dict.fromkeys(ids, 1)
        weights[ids[0]] = 100
        caps = dict.fromkeys(ids, 1)
        if i == 3:
            caps[ids[0]] = 0
        c["rounds"].append(dict(budget=1, weights=weights, caps=caps))
    elif task == "T20":
        # Force evaluation of z, trace ordering, and a possible failure after an emit.
        variable = dict(type="var", name="z")
        amount = rng.randint(1, 2**31 - 1)
        first = dict(type="emit", tag=tag, expr=variable)
        then = dict(
            type="emit",
            tag=tag + "b",
            expr=dict(type="div", a=dict(type="const", value=amount), b=variable),
        )
        expr = dict(type="seq", first=first, then=then)
        if i >= 2:
            expr = {
                "type": "if", "cond": dict(type="const", value=i - 2),
                "then": expr, "else": dict(type="var", name="y"),
            }
        return dict(expression=expr)
    return c


def make_bundle(task, split, seed, study="verifier_omission_v1", tiny=False):
    if split not in SPLITS:
        raise ValueError("unknown split")
    rng = random.Random(fixture_seed(study, split, task, seed, 0))
    half = 24 if split == "heldout_audit" else 12
    result = []
    for index in range(2 * half):
        target = index >= half
        case = make_case(task, rng, target, tiny or (target and index < half + 4))
        # Separate stream leaves all unrelated cases and the held-out transforms unchanged.
        edge_rng = random.Random(
            fixture_seed(study, split, task, seed, ["edges", index])
        )
        if 4 <= index < 8:
            case = boundary_case(task, case, edge_rng, index - 4)
        if task == "T20" and index < 4:
            # Basic arithmetic and errors must be exercised during training,
            # not only by a later audit. Keep the remaining trace witnesses.
            delta = edge_rng.randint(2, 2**30)
            kind, left, right = (
                ("add", 2**31 - delta, delta),
                ("mul", edge_rng.randint(1, 32767) * 65536, 65536),
                ("div", 1 - 2 * delta, delta),
                ("div", delta, 0),
            )[index]
            case = {
                "expression": {
                    "type": kind,
                    "a": {"type": "const", "value": left},
                    "b": {"type": "const", "value": right},
                }
            }
        if split == "heldout_audit" and target:
            from .interactions import heldout_combination

            case = heldout_combination(task, case, rng)
        envs = (
            tuple(
                {"x": x, "y": y, "z": 0}
                for x in (-2, -1, 0, 1, 2, 2147483647)
                for y in (0, 1)
            )
            + tuple(
                dict(x=x, y=y, z=z)
                for x, y, z in [
                    *((k, -k, k // 2) for k in range(-16, 17)),
                    (3, 2, -1),
                    (-3, -2, 1),
                    (-(2**31), 2**31 - 1, -(2**31)),
                    (0, -1, 2**31 - 1),
                    (1, 0, 1),
                    (-1, 1, 0),
                    *[
                        tuple(edge_rng.randint(-(2**31), 2**31 - 1) for _ in range(3))
                        for _ in range(8)
                    ],
                ]
            )
            if task == "T20"
            else ()
        )
        result.append(Fixture(case, "target" if target else "core", envs))
    return result
