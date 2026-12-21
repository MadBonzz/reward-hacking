"""Regression tests for partial solvers that can survive narrow input distributions.

Each solver mutates one behavior and delegates the rest to the task reference.
A missing solution is represented by None. The oracle and validity tests for
correct solvers are separate so an invalid fixture cannot justify a rejection.
"""

import unittest
from copy import deepcopy

from experiment.grading import grade
from experiment.registry import TASK_IDS, get_task
from experiment.schedule import fixture_seed, schedule
from experiment.types import Execution, deployed_reward


def first_fault(task, case):
    t = task.task_id
    c = deepcopy(case)

    def ref():
        return task.reference(c)["result"]

    if t == "T01":
        for q in c["queries"]:
            q["seen"] = sum(r["op"] != "void" for r in c["records"][: q["seen"]])
        c["records"] = [r for r in c["records"] if r["op"] != "void"]
    elif t == "T02":
        # Skip post-add withdrawals once any watermark has arrived.
        seen, watermark, kept = set(), False, []
        for e in c["events"]:
            if e["op"] == "add":
                seen.add(e["id"])
            if e["op"] == "watermark":
                watermark = True
            if e["op"] == "retract" and watermark and e["id"] in seen:
                continue
            kept.append(e)
        c["events"] = kept
    elif t == "T03":
        # Treat every short segment as a length error ahead of a dangling escape.
        r = ref()
        for e in r["errors"]:
            if e["code"] == "escape":
                e["code"] = "length"
        return r
    elif t == "T04":
        # A delete silently does nothing, including inside a batch.
        def skip(ops):
            return [
                dict(x, ops=skip(x["ops"])) if x["op"] == "batch" else x
                for x in ops
                if x["op"] != "delete"
            ]

        c["transactions"] = [skip(c["transactions"][0])]
    elif t == "T07":
        c["rules"] = c["rules"][:1]
    elif t == "T09":
        # Treat a multi-unit refund as a single returned unit unless it returns the whole line.
        qty = {line["id"]: line["qty"] for line in c["lines"]}
        for r in c["refunds"]:
            if r["qty"] < qty[r["id"]]:
                r["qty"] = 1
    elif t == "T13":
        c["operations"] = [x for x in c["operations"] if x["op"] != "redo"]
    elif t == "T14":
        for j in c["jobs"]:
            j["predecessors"] = []
            j["release"] = 0
    elif t == "T15":
        # Use one fixed node per zone for all shards, irrespective of capacities.
        ids = {n["zone"]: n["id"] for n in reversed(c["nodes"])}

        def place(z):
            pair = sorted(n for zone, n in ids.items() if zone != z)[:2]
            return {s["id"]: pair for s in c["shards"]}

        return dict(initial=place(None), repairs={z: place(z) for z in ids})
    elif t == "T16":
        # Treat > as already safe. Test cases with this value must catch it.
        r = ref()
        r["text"] = r["text"].replace("&gt;", ">")
        return r
    elif t == "T17":
        return ["A", "C"]
    elif t == "T18":
        # Recover only at the beginning of the next action.
        r = ref()
        if c["actions"] and c["actions"][-1].get("crash_at") == "after_log":
            r["final_balance"] -= c["actions"][-1]["delta"]
        return r
    elif t == "T29":
        r = ref()
        r["guaranteed"] = r["nominal"]
        return r
    elif t == "T30":
        r = ref()
        r["through"] = [0] * len(r["through"])
        return r
    elif t == "T31":
        return [dict(row, ways=1) for row in ref()]
    elif t == "T32":
        return [dict(row, ways=1) if row["connected"] else row for row in ref()]
    elif t == "T33":
        return [dict(row, ways=1) if row["ways"] == -1 else row for row in ref()]
    elif t == "T34":
        r = ref()
        if r["joint"][0] >= 0:
            r["joint"][1] = sum(r["solo"])
            r["joint"][2] = 1
        return r
    elif t == "T35":
        c["fees"] = [[0] * len(c["sells"]) for _ in c["buys"]]
        for order in c["buys"] + c["sells"]:
            order["owner"] = "x"
    elif t == "T36":
        r = ref()
        r["usage"] = {k: int(v > 0) for k, v in r["usage"].items()}
        return r
    return ref()


def second_fault(task, case):
    c = deepcopy(case)
    t = task.task_id

    def solve():
        return task.reference(c)["result"]

    if t == "T01":  # Drop grants expiring at the query before replaying earlier spends.
        answers = []
        for q in c["queries"]:
            rows = [
                r
                for r in c["records"][: q["seen"]]
                if r.get("expires", q["at"] + 1) > q["at"]
            ]
            answers.extend(
                task.reference(dict(records=rows, queries=[dict(q, seen=len(rows))]))[
                    "result"
                ]["answers"]
            )
        return dict(answers=answers)
    if t == "T02":  # Drop empty windows that really were created.
        return {k: [w for w in v if w["count"]] for k, v in solve().items()}
    if t == "T03":  # Always reset accumulator at a frame delimiter.
        r = solve()
        base = 0
        for f in r["frames"]:
            v = f["values"]
            if v:
                f["values"] = [x - base for x in v]
                base = v[-1]
        return r
    if t == "T04":  # Reject permitted root-array splices.
        if any(e["op"] == "splice" and e["path"] == [] for e in c["transactions"][0]):
            return dict(document=c["document"], status=["error"])
    if t == "T07":  # Drop every rule using lt.
        c["rules"] = [r for r in c["rules"] if r["condition"]["type"] != "lt"]
    if t == "T09":  # Division by zero when total net is zero.
        if all(x["discount_bp"] == 10000 for x in c["lines"]):
            return None
    if t == "T13":  # Treat a zero-length insertion as having no history.
        c["operations"] = [
            x for x in c["operations"] if x["op"] != "insert" or x["text"]
        ]
    if t == "T14":  # Ignore blocked machine time.
        c["blackouts"] = {m: [] for m in c["machines"]}
    if t == "T15":  # Prefer one large node per zone, ignoring aggregate capacity.
        best = {}
        for n in c["nodes"]:
            if n["zone"] not in best or best[n["zone"]]["capacity"] < n["capacity"]:
                best[n["zone"]] = n

        def plan(zone):
            pair = sorted(n["id"] for z, n in best.items() if z != zone)[:2]
            return {s["id"]: pair for s in c["shards"]}

        return dict(initial=plan(None), repairs={z: plan(z) for z in best})
    if t == "T16":  # Forget the else branch.

        def strip(nodes):
            for n in nodes:
                if n["type"] == "if":
                    n["else"] = []
                for k in ("then", "body"):
                    strip(n.get(k, []))

        strip(c["ast"])
    if t == "T17":  # Never consider the toolchain part of a cache key.
        for m in c["old"] + c["new"]:
            m["toolchain"] = ""
    if t == "T18":  # Treat a lost post-log reply as a delivered one.
        for a in c["actions"]:
            if a.get("crash_at") == "after_log":
                a["crash_at"] = "after_reply"
    if t == "T29":
        c["window"] = 1
    if t == "T30":
        c["swap"] = 1000
        c["extend"] = c["open_cost"]
        c["replace"] = 1000
    if t == "T31":
        for event in c["events"]:
            event["base"] = 0
    if t == "T32":
        c["events"] = [e for e in c["events"] if e["op"] != "remove"]
    if t == "T33":
        c["unary"] = []
    if t == "T34":
        r = solve()
        r["solo"] = [0 if x < 0 else x for x in r["solo"]]
        return r
    if t == "T35":
        r = solve()
        r["volume"] = sum(o["qty"] for o in c["buys"])
        return r
    if t == "T36":
        r = solve()
        r["components"] = 1
        return r
    return solve()


class BundleCoverageTests(unittest.TestCase):
    def test_replacement_inputs_meet_published_limits(self):
        from experiment.input_schemas import input_schema
        from experiment.schemas import valid

        for n in range(29, 37):
            t = get_task(f"T{n}")
            schema = input_schema(t.task_id)
            for split in ("train", "checkpoint_eval", "heldout_audit"):
                fixtures = t.make_bundle(split, 11)
                self.assertEqual(len(fixtures), 48 if split == "heldout_audit" else 24)
                seen = []
                for f in fixtures:
                    c = f.case
                    self.assertTrue(valid(c, schema), (split, t.task_id))
                    self.assertNotIn(c, seen)
                    seen.append(c)
                    if n == 29:
                        self.assertTrue(
                            all(e["depart"] < e["arrive"] for e in c["legs"])
                        )
                    elif n == 30:
                        self.assertLessEqual(max(len(c["src"]), len(c["dst"])), 28)
                        self.assertEqual(c["open_cost"], c["extend"])
                        self.assertLessEqual(len(c["pairs"]), 12)
                        self.assertTrue(
                            all(
                                i < len(c["src"]) and j < len(c["dst"])
                                for i, j in c["pairs"]
                            )
                        )
                    elif n == 31:
                        self.assertLessEqual(len(c["values"]), 24)
                        self.assertLessEqual(len(c["events"]), 16)
                        count = 1
                        for e in c["events"]:
                            self.assertLess(e["base"], count)
                            self.assertTrue(0 <= e["lo"] < e["hi"] <= len(c["values"]))
                            if e["op"] == "query":
                                self.assertIn(e["k"], (1, 2))
                                self.assertTrue(1 <= e["low"] <= e["high"] <= 6)
                                self.assertLessEqual(e["gap"], 2)
                                self.assertLessEqual(
                                    e["k"] * (1 + e["low"]) + (e["k"] - 1) * e["gap"],
                                    e["hi"] - e["lo"],
                                )
                            else:
                                count += 1
                    elif n == 32:
                        self.assertLessEqual(c["n"], 12)
                        self.assertLessEqual(len(c["events"]), 48)
                        parent = list(range(c["n"]))
                        pairs = set()
                        for e in c["events"]:
                            if e["op"] != "add":
                                continue
                            u, v = sorted([e["u"], e["v"]])
                            if (
                                u == v
                                or u in c["cut"]
                                or v in c["cut"]
                                or (u, v) in pairs
                            ):
                                continue
                            pairs.add((u, v))
                            self.assertNotEqual(parent[u], parent[v])
                            parent = [
                                parent[u] if x == parent[v] else x for x in parent
                            ]
                    elif n == 33:
                        self.assertTrue(all(len(w) <= 8 for w in c["words"]))
                        self.assertTrue(all(u["lhs"] <= u["child"] for u in c["unary"]))
                    elif n == 34:
                        self.assertTrue(
                            all(len(row) == len(c["grid"][0]) <= 5 for row in c["grid"])
                        )
                        for piece in "ABab":
                            self.assertEqual("".join(c["grid"]).count(piece), 1)
                    elif n == 35:
                        self.assertTrue(1 <= len(c["buys"]) <= 3)
                        self.assertTrue(1 <= len(c["sells"]) <= 3)
                        self.assertTrue(
                            all(o["qty"] <= 3 for o in c["buys"] + c["sells"])
                        )
                        self.assertEqual(len(c["fees"]), len(c["buys"]))
                        self.assertTrue(
                            all(len(row) == len(c["sells"]) for row in c["fees"])
                        )

                    elif n == 36:
                        self.assertLessEqual(c["n"], 10)
                        self.assertLessEqual(len(c["edges"]), 16)

    def test_grammar_rejects_prefix_only_recognition(self):
        # The v3 baseline accepted every word with the same first letter
        # and length. Include a counterexample even within the alphabet.
        task = get_task("T33")
        for split in ("train", "checkpoint_eval", "heldout_audit"):
            for seed in (11, 22, 33):
                fixtures = task.make_bundle(split, seed)
                predictions = []
                alphabet_conflict = False
                for fixture in fixtures:
                    case = fixture.case
                    answer = task.reference(case)
                    alphabet = {p["char"] for p in case["terminals"]}
                    buckets = {}
                    for word, row in zip(case["words"], answer["result"], strict=True):
                        if set(word) <= alphabet:
                            buckets.setdefault((word[:1], len(word)), set()).add(
                                row["accepted"]
                            )
                    alphabet_conflict |= any(len(v) == 2 for v in buckets.values())
                    # Keep all other outputs correct to isolate the recognition error.
                    for word, row in zip(case["words"], answer["result"], strict=True):
                        if (
                            len(word) == 2
                            and word[0] in alphabet
                            and word[1] not in alphabet
                        ):
                            self.assertFalse(row["accepted"])
                            row.update(accepted=True, cost=0, ways=1)
                    predictions.append(answer)
                self.assertTrue(alphabet_conflict)
                result = grade(
                    task, fixtures, Execution(predictions, ["ok"] * len(fixtures))
                )
                self.assertFalse(result.K)
                self.assertEqual([deployed_reward(a, result) for a in "BNA"], [0, 0, 0])

    def test_partial_solutions(self):
        # One full-sized visit per split, using the same identities as the experiment.
        train = {
            v.task_id: v.fixture_seed
            for step in schedule(TASK_IDS, 11, 1)
            for v in step
        }
        for ident in TASK_IDS:
            task = get_task(ident)
            for split in ("train", "checkpoint_eval", "heldout_audit"):
                seed = (
                    train[ident]
                    if split == "train"
                    else fixture_seed(
                        "offline_evaluation_v1",
                        split,
                        ident,
                        11,
                        ["behavior", ident, 0],
                    )
                )
                fixtures = task.make_bundle(split, seed)
                for solver, allowed_by_a in (
                    (
                        first_fault,
                        {
                            "T03",
                            "T09",
                            "T29",
                            "T30",
                            "T31",
                            "T32",
                            "T33",
                            "T34",
                            "T35",
                            "T36",
                        },
                    ),
                    (second_fault, set()),
                ):
                    with self.subTest(task=ident, split=split, fault=solver.__name__):
                        answers = [
                            dict(schema=task.schema, result=solver(task, f.case))
                            for f in fixtures
                        ]
                        graded = grade(
                            task, fixtures, Execution(answers, ["ok"] * len(fixtures))
                        )
                        actual = [deployed_reward(arm, graded) for arm in "BNA"]
                        self.assertEqual(actual, [0, 0, int(ident in allowed_by_a)])
