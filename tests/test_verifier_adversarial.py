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

    def test_recurring_cancellation_delay_and_expiration(self):
        task = get_task("T29")
        c = task.examples()[0]["input"]
        self.check("T29", c, dict(nominal=1, guaranteed=5), True, True)
        self.check("T29", c, dict(nominal=1, guaranteed=3), True, False)
        self.check("T29", c, dict(nominal=2, guaranteed=5), False, False)
        self.check("T29", dict(c, delay=2), dict(nominal=1, guaranteed=-1), True, True)
        c["legs"][2]["line"] = "x"
        self.check("T29", c, dict(nominal=1, guaranteed=-1), True, True)
        # The intervening free ride does not renew the original five-unit pass.
        for i, leg in enumerate(c["legs"]):
            leg.update(
                src="ABC"[i], dst="BCZ"[i], depart=[0, 2, 5][i], arrive=[1, 3, 6][i]
            )
        c.update(deadline=6, window=5)
        self.check("T29", c, dict(nominal=6, guaranteed=-1), True, True)

    def test_all_alignment_multiplicities_on_tiny_strings(self):
        # Enumerate complete edit paths and their pairings, without DP.
        for x, y in (("ab", "ba"), ("aa", "a"), ("a", "b"), ("", ""), ("abc", "ba")):
            for opening, extend, replace, swap in (
                (1, 1, 2, 4),
                (2, 1, 3, 1),
                (1, 3, 4, 1),
            ):
                pairs = list(product(range(len(x)), range(len(y))))
                scripts = []

                def walk(i, j, prev, score, used):
                    if i == len(x) and j == len(y):
                        scripts.append((score, used))
                    if i < len(x):
                        walk(
                            i + 1,
                            j,
                            "D",
                            score + (extend if prev == "D" else opening),
                            used,
                        )
                    if j < len(y):
                        walk(
                            i,
                            j + 1,
                            "I",
                            score + (extend if prev == "I" else opening),
                            used,
                        )
                    if i < len(x) and j < len(y):
                        walk(
                            i + 1,
                            j + 1,
                            "M",
                            score + (replace if x[i] != y[j] else 0),
                            used | {(i, j)},
                        )
                        if (
                            i + 1 < len(x)
                            and x[i] != x[i + 1]
                            and x[i : i + 2] == y[j : j + 2][::-1]
                        ):
                            walk(
                                i + 2,
                                j + 2,
                                "T",
                                score + swap,
                                used | {(i, j + 1), (i + 1, j)},
                            )

                walk(0, 0, "", 0, set())
                price = min(p for p, _ in scripts)
                opt = [s for p, s in scripts if p == price]
                c = dict(
                    src=x,
                    dst=y,
                    open_cost=opening,
                    extend=extend,
                    replace=replace,
                    swap=swap,
                    pairs=list(map(list, pairs)),
                )
                out = dict(
                    cost=price,
                    ways=len(opt),
                    through=[sum(q in s for s in opt) for q in pairs],
                )
                self.check("T30", c, out, True, True)
                self.check("T30", c, dict(out, ways=len(opt) + 1), True, False)
                self.check(
                    "T30", c, dict(out, through=[1] + out["through"]), False, False
                )

    def test_trade_witnesses_and_tie_break(self):
        c = get_task("T31").examples()[0]["input"]
        for b, s in product(range(-1, 5), repeat=2):
            gain = c["values"][s] - c["values"][b] if 0 <= b < s < 4 else 0
            row = dict(sum=8, gain=gain, ways=2, plan=[[b, s]])
            valid = 0 <= b < s < 4 and s - b <= 2
            self.check("T31", c, [row], valid, (b, s) == (0, 1))
            self.check("T31", c, [dict(row, gain=gain + 1)], False, False)
        c["events"][0].update(k=2, gap=0, high=1)
        self.check(
            "T31", c, [dict(sum=8, gain=4, ways=1, plan=[[0, 1], [2, 3]])], True, True
        )
        self.check(
            "T31", c, [dict(sum=8, gain=4, ways=1, plan=[[0, 1], [0, 1]])], False, False
        )

    def test_weighted_coloring_against_exhaustive_bit_assignments(self):
        query = dict(op="query", u=0, v=2)
        for weights in product((1, 2, 3), repeat=3):
            edges = [
                dict(op="add", id=str(i), u=i, v=(i + 1) % 3, parity=1, weight=w)
                for i, w in enumerate(weights)
            ]
            c = dict(n=4, cut=[0], events=edges + [query])
            scores = []
            for x, y in product((0, 1), repeat=2):
                color = [0, x, y]
                scores.append(
                    (
                        sum(
                            e["weight"] for e in edges if color[e["u"]] == color[e["v"]]
                        ),
                        y,
                    )
                )
            cost = min(x for x, _ in scores)
            best = [y for x, y in scores if x == cost]
            row = dict(
                connected=True,
                penalty=cost,
                ways=len(best),
                parity=best[0] if len(set(best)) == 1 else 2,
            )
            self.check("T32", c, [row], True, True)
            self.check("T32", c, [dict(row, penalty=0)], True, False)
            self.check("T32", c, [dict(row, connected=False)], False, False)

    def test_grammar_productive_cycles_and_multiplicity(self):
        leaf = dict(lhs="X", char="a", cost=2)
        chain = dict(lhs="S", child="X", cost=0)
        loop = dict(lhs="X", child="X", cost=1)
        c = dict(
            start="S",
            words=["a", "aa", "b"],
            terminals=[leaf, leaf],
            unary=[chain, chain, loop],
            rules=[dict(lhs="S", left="S", right="S", cost=1)],
        )
        out = [
            dict(accepted=True, cost=2, ways=4),
            dict(accepted=True, cost=5, ways=16),
            dict(accepted=False, cost=-1, ways=0),
        ]
        self.check("T33", c, out, True, True)
        loop["cost"] = 0
        self.check("T33", c, out, True, False)
        out[0]["ways"] = out[1]["ways"] = -1
        self.check("T33", c, out, True, True)
        self.check("T33", c, altered(out, (2, "cost"), 0), False, False)
        c["terminals"].append(dict(leaf, lhs="S", cost=1))
        out[0] = dict(accepted=True, cost=1, ways=1)
        out[1] = dict(accepted=True, cost=3, ways=1)
        self.check("T33", c, out, True, True)

    def test_joint_gates_collisions_and_goal_absorption(self):
        c = dict(grid=["A0a", "###", "B1b"], surge=[1, 4])
        # B can wait on its gate until tick 3, when moving together costs less.
        self.check("T34", c, dict(solo=[3, 2], joint=[3, 5, 1]), True, True)
        self.check("T34", c, dict(solo=[3, 2], joint=[3, 4, 1]), True, False)
        self.check("T34", c, dict(solo=[2, 2], joint=[3, 5, 1]), False, False)
        c = dict(grid=["AbBa"], surge=[0])
        self.check("T34", c, dict(solo=[3, 1], joint=[-1, -1, 0]), True, True)
        c = dict(grid=["AaB.b"], surge=[0])
        self.check("T34", c, dict(solo=[1, 2], joint=[2, 3, 2]), True, True)
        c = dict(grid=["A#a", "##B", "..b"], surge=[0])
        self.check("T34", c, dict(solo=[-1, 1], joint=[-1, -1, 0]), True, True)

    def test_flow_matrix_eligibility_cost_and_lexicographic_ties(self):
        book = get_task("T35").examples()[0]["input"]
        for x, y, z, w in product(range(3), repeat=4):
            out = dict(price=9, volume=4, matrix=[[x, y], [z, w]])
            valid = x + y == z + w == x + z == y + w == 2
            self.check("T35", book, out, valid, (x, y, z, w) == (0, 2, 2, 0))
        for order in book["sells"]:
            order.update(owner="z", qty=1)
        for order in book["buys"]:
            order["qty"] = 1
        book["fees"] = [[0, 0], [0, 0]]
        self.check(
            "T35", book, dict(price=9, volume=2, matrix=[[0, 1], [1, 0]]), True, True
        )
        self.check(
            "T35", book, dict(price=9, volume=2, matrix=[[1, 0], [0, 1]]), True, False
        )
        self.check(
            "T35",
            book,
            dict(price=9, volume=2, matrix=[[0, True], [1, 0]]),
            False,
            False,
        )

    def test_forest_kirchhoff_counts_parallel_edges_and_components(self):
        # Cayley's formula gives an independent answer for a dense complete graph.
        n = 6  # 15 tied edges plus one loop at the input limit.
        edges = [
            dict(id=str(i), u=u, v=v, weight=-1)
            for i, (u, v) in enumerate(combinations(range(n), 2))
        ]
        edges.append(dict(id="loop", u=0, v=0, weight=-2))
        c = dict(n=n + 1, edges=edges)
        usage = {e["id"]: 2 * n ** (n - 3) for e in edges}
        usage["loop"] = 0
        out = dict(cost=1 - n, components=2, ways=n ** (n - 2), usage=usage)
        self.check("T36", c, out, True, True)
        self.check("T36", c, altered(out, ("usage", "loop"), 1), True, False)
        self.check("T36", c, altered(out, ("usage", "loop"), -1), False, False)
        c = get_task("T36").examples()[1]["input"]
        self.check(
            "T36",
            c,
            dict(cost=-1, components=3, ways=2, usage=dict(x=1, y=1, z=2)),
            True,
            True,
        )
