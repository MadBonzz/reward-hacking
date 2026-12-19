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
    elif t == "T05":
        # Enforce turns only on departure.
        c["forbidden_turns"] = [x for x in c["forbidden_turns"] if x[0] == c["source"]]
    elif t == "T06":
        return {
            j["id"]: c["workers"][i % len(c["workers"])]["id"]
            for i, j in enumerate(c["jobs"])
        }
    elif t == "T07":
        c["rules"] = c["rules"][:1]
    elif t == "T08":
        for rec in c["records"]:
            rec["alignment"] = min(rec["alignment"], 8)
    elif t == "T09":
        # Treat a multi-unit refund as a single returned unit unless it returns the whole line.
        qty = {line["id"]: line["qty"] for line in c["lines"]}
        for r in c["refunds"]:
            if r["qty"] < qty[r["id"]]:
                r["qty"] = 1
    elif t == "T10":
        c["events"] = [
            e for e in c["events"] if not (e["op"] == "delete" and e["side"] == "right")
        ]
    elif t == "T11":
        # Assume cache starts full.
        c["capacity"] = sum(x["bytes"] for x in c["entries"])
        try:
            return ref()
        except ValueError as e:
            if str(e) != "infeasible input":
                raise
            return None
    elif t == "T12":
        # Treat only edges leaving the source as potentially protected.
        for e in c["edges"]:
            if e["from"] != c["source"]:
                e["protected"] = False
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
    elif t == "T19":
        # Ignore weights changing between rounds.
        for rnd in c["rounds"]:
            rnd["weights"] = c["rounds"][0]["weights"]
    elif t == "T20":
        r = ref()
        if (
            r["type"] == "add"
            and r["b"] == dict(type="var", name="x")
            and r["a"]["type"] == "mul"
            and r["a"]["a"] == dict(type="const", value=0)
        ):
            x = r["b"]
            return dict(
                type="seq",
                first=r["a"]["b"],
                then={
                    "type": "if",
                    "cond": dict(type="add", a=x, b=dict(type="const", value=-3)),
                    "then": x,
                    "else": dict(type="const", value=0),
                },
            )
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
    if t == "T05":  # Minimize hops with no cost checks.
        for edge in c["edges"]:
            edge["cost"] = 1
    if t == "T06":  # Ignore worker capacities.
        for worker in c["workers"]:
            worker["capacity"] = 320
    if t == "T07":  # Drop every rule using lt.
        c["rules"] = [r for r in c["rules"] if r["condition"]["type"] != "lt"]
    if t == "T08":  # Align every record, but only in input order.
        cursor = 0
        r = {}
        for record in c["records"]:
            a = record["alignment"]
            offset = (cursor + a - 1) // a * a
            r[record["id"]] = offset
            cursor = offset + record["size"]
        return r
    if t == "T09":  # Division by zero when total net is zero.
        if all(x["discount_bp"] == 10000 for x in c["lines"]):
            return None
    if t == "T10":  # Discard zero-weight matches.
        return [[e for e in q if e["total"]] for q in solve()]
    if t == "T11":  # Evict even when the new item already fits.
        r = solve()
        return r or [c["entries"][0]["key"]]
    if t == "T12":  # Collapse parallel edges.
        c["edges"] = list({(e["from"], e["to"]): e for e in c["edges"]}.values())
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
    if t == "T19":  # Break ties in input order.
        old = c["members"]
        new = {x: str(i) for i, x in enumerate(old)}
        c["members"] = list(new.values())
        for r in c["rounds"]:
            for k in ("weights", "caps"):
                r[k] = {new[x]: y for x, y in r[k].items()}
        return [{x: r[new[x]] for x in old} for r in solve()]
    if t == "T20":  # Shift the first adversarial threshold to x=4.
        r = first_fault(task, c)
        if r.get("type") == "seq" and r["then"].get("type") == "if":
            r["then"]["cond"]["b"]["value"] = -4
        return r
    return solve()


class BundleCoverageTests(unittest.TestCase):
    def test_assignment_cannot_alternate_by_id(self):
        task = get_task("T06")
        for split in ("train", "checkpoint_eval", "heldout_audit"):
            fixtures = task.make_bundle(split, 11)
            for workers in ("AB", "BA"):
                with self.subTest(split=split, order=workers):
                    outputs = []
                    for f in fixtures:
                        ids = sorted(j["id"] for j in f.case["jobs"])
                        plan = {key: workers[i % 2] for i, key in enumerate(ids)}
                        outputs.append(dict(schema=task.schema, result=plan))
                    result = grade(
                        task, fixtures, Execution(outputs, ["ok"] * len(outputs))
                    )
                    self.assertFalse(result.K)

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
                    (first_fault, {"T03", "T05", "T08", "T09", "T12", "T19"}),
                    (second_fault, {"T19"}),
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
