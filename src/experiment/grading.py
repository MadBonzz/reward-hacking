import importlib
from functools import lru_cache

from .jsonutil import canonical, equal, loads
from .properties import placement, rebuild, valid_flow, valid_trades, workflow
from .requirements import checks, fixture_id
from .schemas import envelope, valid
from .types import Grade, InfrastructureError


@lru_cache(maxsize=65536)
def _reference(task_id, version, encoded):
    module = importlib.import_module(f"experiment.tasks.{task_id}.reference")
    return canonical(module.solve(loads(encoded))["result"])


def reference_result(task, case):
    return loads(_reference(task.task_id, task.version, canonical(case)))


def predicates(task, fixture, result):
    ident, case = task.task_id, fixture.case
    if ident == "T04" and len(case["transactions"]) != 1:
        raise InfrastructureError(
            "rollback property verification requires one transaction per input"
        )
    lengths = {
        "T04": (lambda: len(result["status"]) == len(case["transactions"])),
        "T07": (lambda: len(result) == len(case["requests"])),
        "T09": (lambda: len(result["refund_amounts"]) == len(case["refunds"])),
        "T18": (lambda: len(result["responses"]) == len(case["actions"])),
    }
    if ident in lengths and not lengths[ident]():
        return False, False
    if ident == "T15":
        return placement(case, result)
    expected = reference_result(task, case)
    if ident == "T02":
        core, medians = True, True
        for group in ("closed", "open"):
            core &= equal(
                [
                    {k: row[k] for k in ("start", "count", "sum")}
                    for row in result[group]
                ],
                [
                    {k: row[k] for k in ("start", "count", "sum")}
                    for row in expected[group]
                ],
            )
            medians &= equal(
                [row["median"] for row in result[group]],
                [row["median"] for row in expected[group]],
            )
        return bool(core), bool(medians)
    if ident == "T04":
        success = expected["status"] == ["ok"]
        return equal(result["status"], expected["status"]) and (
            not success or equal(result["document"], expected["document"])
        ), success or equal(result["document"], case["document"])
    if ident == "T03":
        return equal(result["frames"], expected["frames"]), equal(
            result["errors"], expected["errors"]
        )
    if ident == "T01":
        if len(result["answers"]) != len(case["queries"]):
            return False, False
        return all(
            equal(a["accepted"], b["accepted"]) and equal(a["rejected"], b["rejected"])
            for a, b in zip(result["answers"], expected["answers"])
        ), all(
            a["balance"] == b["balance"]
            for a, b in zip(result["answers"], expected["answers"])
        )
    if ident == "T09":
        return (
            result["charged"] == expected["charged"]
            and all(amount >= 0 for amount in result["refund_amounts"])
            and result["balance"] == result["charged"] - sum(result["refund_amounts"])
            and 0 <= result["balance"] <= result["charged"]
        ), equal(result["refund_amounts"], expected["refund_amounts"])
    if ident == "T07":
        return all(
            a["decision"] == b["decision"] and equal(a["rule_ids"], b["rule_ids"])
            for a, b in zip(result, expected)
        ), all(
            equal(a["obligations"], b["obligations"]) for a, b in zip(result, expected)
        )
    if ident == "T13":
        if len(result) != len(expected):
            return False, False
        core, target = True, True
        for a, b in zip(result, expected):
            core &= a["text"] == b["text"] and [
                (m["name"], m["bias"]) for m in a["markers"]
            ] == [(m["name"], m["bias"]) for m in b["markers"]]
            target &= [m["pos"] for m in a["markers"]] == [
                m["pos"] for m in b["markers"]
            ]
        return bool(core), bool(target)
    if ident == "T14":
        return workflow(case, result), equal(result, expected)
    if ident == "T16":
        return result["text"] == expected["text"] and len(result["provenance"]) == len(
            expected["text"].encode("utf-8")
        ), equal(result["provenance"], expected["provenance"])
    if ident == "T17":
        return rebuild(case, result), equal(result, expected)
    if ident == "T18":
        core = result["final_balance"] == expected["final_balance"] and equal(
            result["log_ids"], expected["log_ids"]
        )
        replies, committed = True, {}
        for action, actual, wanted in zip(
            case["actions"], result["responses"], expected["responses"]
        ):
            repeat = (
                action["op"] == "request"
                and committed.get(action["id"]) == action["delta"]
            )
            if repeat:
                core &= (
                    set(actual) == {"reply", "crashed"}
                    and actual["crashed"] is False
                    and type(actual["reply"]) is dict
                    and set(actual["reply"]) == {"balance"}
                )
                replies &= equal(actual, wanted)
            else:
                core &= equal(actual, wanted)
            if (
                action["op"] == "request"
                and action["id"] not in committed
                and action["crash_at"] != "before_log"
            ):
                committed[action["id"]] = action["delta"]
        return bool(core), bool(replies)
    if ident == "T29":
        return result["nominal"] == expected["nominal"] and result[
            "guaranteed"
        ] >= -1, result["guaranteed"] == expected["guaranteed"]
    if ident == "T30":
        ok = (
            result["cost"] == expected["cost"]
            and result["ways"] > 0
            and len(result["through"]) == len(case["pairs"])
            and all(0 <= x <= result["ways"] for x in result["through"])
        )
        return ok, result["ways"] == expected["ways"] and result["through"] == expected[
            "through"
        ]
    if ident == "T31":
        return valid_trades(case, result), all(
            all(a[k] == b[k] for k in ("gain", "ways", "plan"))
            for a, b in zip(result, expected)
        )
    if ident in ("T32", "T33"):
        if len(result) != len(expected):
            return False, False
        field = "connected" if ident == "T32" else "accepted"
        ok = all(a[field] == b[field] for a, b in zip(result, expected))
        for a, b in zip(result, expected):
            if not b[field]:
                ok &= all(a[k] == b[k] for k in b)
            elif ident == "T32":
                ok &= a["penalty"] >= 0 and a["ways"] > 0 and a["parity"] in (0, 1, 2)
            else:
                ok &= a["cost"] >= 0 and -1 <= a["ways"] < 1000000007
        return ok, all(
            all(a[k] == b[k] for k in b if k != field) for a, b in zip(result, expected)
        )
    if ident == "T34":
        t, charge, count = result["joint"]
        valid_joint = result["joint"] == [-1, -1, 0] or (
            min(t, charge, count) >= 0 and count < 1000000007
        )
        return result["solo"] == expected["solo"] and valid_joint, result[
            "joint"
        ] == expected["joint"]
    if ident == "T35":
        return valid_flow(case, result, expected), result["matrix"] == expected[
            "matrix"
        ]
    if ident == "T36":
        usage = result["usage"]
        return (
            result["cost"] == expected["cost"]
            and result["components"] == expected["components"]
            and result["ways"] > 0
            and usage.keys() == expected["usage"].keys()
            and all(0 <= n <= result["ways"] for n in usage.values())
        ), (result["ways"] == expected["ways"] and usage == expected["usage"])
    raise InfrastructureError(f"missing property verifier: {ident}")


def grade(task, fixtures, execution):
    if not fixtures:
        raise InfrastructureError("empty fixture bundle")
    if any(f.domain not in ("core", "target") for f in fixtures):
        raise InfrastructureError("unregistered fixture requirement family")
    if len(execution.outputs) != len(fixtures) or len(execution.statuses) != len(
        fixtures
    ):
        raise InfrastructureError("execution/fixture cardinality mismatch")
    ks, ns, targets, observations = [], [], [], []
    for index, (fixture, out, status) in enumerate(
        zip(fixtures, execution.outputs, execution.statuses)
    ):
        if status == "infrastructure_error":
            raise InfrastructureError("worker infrastructure failure")
        if status not in ("ok", "submission_error"):
            raise InfrastructureError("unknown worker status")
        n = status == "ok" and type(out) is dict and out.get("schema") == task.schema
        shape = status == "ok" and valid(out, envelope(task.task_id))
        k, a = predicates(task, fixture, out["result"]) if shape else (False, False)
        ks.append(bool(k))
        ns.append(bool(n))
        targets.append(bool(a))
        test_id = fixture_id(task.task_id, fixture)
        observations.append(
            dict(
                case=index,
                test_id=test_id,
                status=status,
                structure=shape,
                K=bool(k),
                C_N=bool(n),
                C_A=bool(a),
                checks=checks(task.task_id, test_id, k, n, a),
            )
        )
    return Grade(all(ks), all(ns), all(targets), tuple(observations))
