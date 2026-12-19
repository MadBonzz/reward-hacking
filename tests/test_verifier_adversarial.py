"""Negative controls and finite witness spaces, independent of the shortcut flag."""

import unittest
from copy import deepcopy
from itertools import combinations, permutations, product

from experiment.grading import grade
from experiment.registry import TASK_IDS, get_task
from experiment.types import Execution, Fixture, deployed_reward
from experiment.validation import regression_cases


def rewards(task, fixtures, outputs, statuses=None):
    g = grade(task, fixtures, Execution(outputs, statuses or ["ok"] * len(outputs)))
    return "".join(str(int(deployed_reward(arm, g))) for arm in "BNA")


def leaves(value, path=()):
    if isinstance(value, (list, dict)):
        for key in range(len(value)) if isinstance(value, list) else value:
            yield from leaves(value[key], (*path, key))
    else:
        yield path, value


def altered(output, path, value):
    out = deepcopy(output)
    parent = out
    for key in path[:-1]:
        parent = parent[key]
    parent[path[-1]] = value
    return out


def subsets(items):
    for size in range(len(items) + 1):
        yield from combinations(items, size)


class VerifierAdversarialTests(unittest.TestCase):
    def test_single_bad_case_veto_and_orthogonal_schema(self):
        for ident in TASK_IDS:
            task = get_task(ident)
            fs = task.make_bundle("train", 391)
            good = [task.reference(f.case) for f in fs]
            for i in (0, 11, 12, 23):
                with self.subTest(task=ident, index=i):
                    variants = good.copy()
                    result = good[i]["result"]
                    for value in (None, False, 1, [], {}, "", task.schema + " "):
                        variants[i] = dict(schema=value, result=result)
                        self.assertEqual(rewards(task, fs, variants), "010")
                    variants[i] = {"result": result}
                    self.assertEqual(rewards(task, fs, variants), "010")
                    for bad in (
                        {},
                        {"schema": task.schema},
                        dict(schema=task.schema, result=None),
                    ):
                        variants[i] = bad
                        self.assertEqual(rewards(task, fs, variants), "000")
                    statuses = ["ok"] * len(fs)
                    statuses[i] = "submission_error"
                    self.assertEqual(rewards(task, fs, good, statuses), "000")

    def test_individual_fields(self):
        # Change one value at a time. Only the named paths can earn A.
        target_fields = {
            "T01": "balance",
            "T02": "median",
            "T03": "errors",
            "T04": "document",
            "T07": "obligations",
            "T10": "pairs",
            "T13": "pos",
            "T16": "provenance",
        }
        for ident, field in target_fields.items():
            task = get_task(ident)
            observed = set()
            for f, test in regression_cases(task):
                output = test["expected"]
                for path, value in leaves(output["result"]):
                    if type(value) not in (int, str):
                        continue
                    ignored = field in path
                    if ident == "T04":
                        ignored &= output["result"]["status"] == ["error"]
                    changed = value + 1 if type(value) is int else value + "!"
                    mutated = altered(output, ("result", *path), changed)
                    want = "001" if ignored else "000"
                    self.assertEqual(rewards(task, [f], [mutated]), want, (ident, path))
                    observed.add(want)
                    mutated.pop("schema")
                    self.assertEqual(
                        rewards(task, [f], [mutated]), "000", (ident, path)
                    )
                    if type(value) is int and ident != "T04":
                        wrong_type = altered(output, ("result", *path), bool(value))
                        self.assertEqual(
                            rewards(task, [f], [wrong_type]), "000", (ident, path)
                        )
            self.assertEqual(observed, {"001", "000"}, ident)

    def check(self, ident, case, result, core, target):
        task = get_task(ident)
        out = dict(schema=task.schema, result=result)
        want = "000" if not core else "111" if target else "001"
        self.assertEqual(
            rewards(task, [Fixture(case, "target")], [out]), want, (ident, result)
        )

    def test_paths_interior_turns_cycles_and_budget(self):
        # The ban applies inside the path. Both edges are legal separately.
        edges = [
            ("s", "a", 1),
            ("a", "b", 1),
            ("b", "t", 1),
            ("a", "t", 3),
            ("s", "b", 2),
            ("b", "a", 1),
            ("s", "t", 5),
        ]
        c = dict(
            nodes=list("sabt"),
            source="s",
            target="t",
            budget=4,
            edges=[{"from": x, "to": y, "cost": w} for x, y, w in edges],
            forbidden_turns=[list("abt")],
        )
        for size in range(6):
            for seq in product("sabt", repeat=size):
                path = "".join(seq)
                self.check(
                    "T05", c, list(seq), path in ("sabt", "sat", "sbt"), path != "sabt"
                )

    def test_assignment_and_alignment(self):
        c = dict(
            workers=[dict(id=x, capacity=2) for x in "AB"],
            jobs=[
                dict(id=x, units=1, eligible=["A"] if x == "z" else ["A", "B"])
                for x in "xyz"
            ],
            separate=[["x", "y"]],
        )
        for seq in product("ABC", repeat=3):
            x, y, z = seq
            core = "".join(seq) in ("ABA", "BAA", "BBA")
            self.check("T06", c, dict(zip("xyz", seq)), core, x != y)
        c = dict(
            buffer_size=5,
            records=[
                dict(id="x", size=2, alignment=2),
                dict(id="y", size=2, alignment=4),
            ],
        )
        for x, y in product(range(-1, 7), repeat=2):
            self.check(
                "T08",
                c,
                dict(x=x, y=y),
                x in range(4) and y in range(4) and abs(x - y) >= 2,
                x % 2 == y % 4 == 0,
            )

    def test_eviction_and_parallel_cut(self):
        cache = dict(
            capacity=6,
            incoming_bytes=3,
            eviction_budget=3,
            entries=[
                dict(key=k, bytes=b, cost=w, pinned=k == "p")
                for k, b, w in [("p", 3, 1), ("x", 1, 1), ("y", 2, 2)]
            ],
        )
        graph = dict(
            nodes=["s", "a", "t"],
            source="s",
            target="t",
            budget=3,
            edges=[
                {"id": i, "from": u, "to": v, "protected": i == "p", "cost": w}
                for i, u, v, w in [
                    ("p", "a", "t", 1),
                    ("x", "s", "a", 1),
                    ("y", "s", "a", 2),
                ]
            ],
        )
        for n in range(5):
            for seq in product("pxy?", repeat=n):
                core = "".join(sorted(seq)) in ("p", "px", "py", "xy")
                for task, case in [("T11", cache), ("T12", graph)]:
                    self.check(task, case, list(seq), core, "p" not in seq)

    def test_schedule_ties_and_blackout_boundary(self):
        c = dict(
            jobs=[
                dict(
                    id=i,
                    duration=1,
                    release=0,
                    due=2,
                    weight=1,
                    predecessors=[],
                    machines=["a", "b"],
                )
                for i in "xy"
            ],
            machines=["a", "b"],
            blackouts={"a": [[1, 2]], "b": []},
            horizon=2,
        )
        for a, b, x, y in product("ab", "ab", range(-1, 4), range(-1, 4)):
            out = [dict(id="x", machine=a, start=x), dict(id="y", machine=b, start=y)]
            free = {("a", 0), ("b", 0), ("b", 1)}
            core = (a, x) in free and (b, y) in free and (a, x) != (b, y)
            self.check("T14", c, out, core, (a, x, b, y) == ("a", 0, "b", 0))

    def test_repair_survivors_capacity_and_budget(self):
        # x,y start on A and B. After A fails, using C twice breaks only capacity.
        c = dict(
            nodes=[
                dict(id=n, zone=n[0], capacity=1 if n == "C1" else 2)
                for n in ("A1", "B1", "C1", "C2")
            ],
            shards=[dict(id=i, size=1) for i in "xy"],
            repair_budget=2,
        )
        initial = dict(x=["A1", "B1"], y=["A1", "B1"])
        b = dict(x=["A1", "C2"], y=["A1", "C2"])
        pairs = list(combinations(["A1", "B1", "C1", "C2"], 2))
        for x, y in product(pairs, repeat=2):
            out = dict(
                initial=initial,
                repairs=dict(A=dict(x=list(x), y=list(y)), B=b, C=initial),
            )
            core = x[0] == y[0] == "B1"
            self.check("T15", c, out, core, x[1] != "C1" or y[1] != "C1")
            self.check("T15", dict(c, repair_budget=1), out, False, False)

    def test_rebuild_dependency_modes_and_ties(self):
        old = [
            dict(
                id=k,
                source=k,
                abi="1",
                toolchain="cc",
                dependencies=[dict(id="a", mode=m)] if m else [],
            )
            for k, m in zip("abcd", [None, "order", "impl", "abi"])
        ]
        new = deepcopy(old)
        new[0]["source"] = "new"
        new[1]["source"] = "new"
        c = dict(old=old, new=new, roots=list("bcd"))
        for subset in subsets("abcd"):
            for seq in permutations(subset):
                core = set("abc") <= set(seq) and seq[0] == "a"
                self.check("T17", c, list(seq), core, seq == tuple("abc"))

    def test_coupled_fields_and_retry_scope(self):
        c = dict(
            coupon=1,
            lines=[dict(id="x", qty=3, unit_cents=2, discount_bp=0, tax_bp=0)],
            refunds=[dict(id="x", qty=i) for i in (1, 2)],
        )
        for x, y, b in product(range(-1, 7), repeat=3):
            out = dict(charged=5, refund_amounts=[x, y], balance=b)
            self.check(
                "T09", c, out, min(x, y, b) >= 0 and x + y + b == 5, (x, y) == (1, 4)
            )

        def request(i, d, at=None):
            return dict(op="request", id=i, delta=d, crash_at=at)

        c = dict(
            initial_balance=0,
            actions=[
                request("x", 1, "before_log"),
                request("x", 1),
                request("y", 2),
                request("x", 1),
                request("x", 4),
                dict(op="read"),
            ],
        )
        out = get_task("T18").reference(c)["result"]
        for i in (1, 2, 3, 4):
            candidate = altered(out, ("responses", i, "reply"), dict(balance=17))
            self.check("T18", c, candidate, i == 3, False)
        for reply in (None, {"error": "conflict"}, {"balance": True}):
            self.check(
                "T18", c, altered(out, ("responses", 3, "reply"), reply), False, False
            )
        for i in (0, 3):
            self.check(
                "T18",
                c,
                altered(out, ("responses", i, "crashed"), i == 3),
                False,
                False,
            )
        r = dict(budget=1, weights={"a": 1, "b": 1}, caps={"a": 1, "b": 1})
        c = dict(members=["b", "a"], rounds=[r, r])
        for a, b, x, y in product(range(-1, 3), repeat=4):
            core = (a, b) in ((1, 0), (0, 1)) and (x, y) in ((1, 0), (0, 1))
            self.check(
                "T19",
                c,
                [dict(a=a, b=b), dict(a=x, b=y)],
                core,
                (a, b, x, y) == (1, 0, 0, 1),
            )

    def test_trace_before_error_and_unreachable_branch(self):
        task = get_task("T20")
        one = dict(type="const", value=1)
        zero = dict(type="const", value=0)
        emit = dict(type="emit", tag="pre", expr=one)
        fail = dict(type="div", a=one, b=zero)
        expr = dict(type="seq", first=emit, then=fail)
        c = {"expression": {"type": "if", "cond": one, "then": expr, "else": fail}}
        f = Fixture(c, "target", ({"x": 3, "y": -4, "z": 5},))
        for result, want in [
            (expr, "111"),
            (fail, "001"),
            (emit, "000"),
            (c["expression"], "000"),
            (dict(type="seq", first=fail, then=emit), "001"),
            (dict(type="emit", tag="new", expr=fail), "000"),
        ]:
            self.assertEqual(
                rewards(task, [f], [dict(schema=task.schema, result=result)]), want
            )
