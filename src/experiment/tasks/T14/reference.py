def solve(case, _shortcut=False):
    jobs = {j["id"]: j for j in case["jobs"]}
    ids, best, best_plan = sorted(jobs), None, None
    def search(plan, ends):
        nonlocal best, best_plan
        if len(plan) == len(jobs):
            objective = (sum(jobs[i]["weight"] * max(0, plan[i][1] + jobs[i]["duration"] - jobs[i]["due"]) for i in ids), max((plan[i][1] + jobs[i]["duration"] for i in ids), default=0), tuple((plan[i][1], plan[i][0]) for i in ids))
            if best is None or objective < best:
                best, best_plan = objective, dict(plan)
            return _shortcut
        for ident in ids:
            j = jobs[ident]
            if ident in plan or any(p not in plan for p in j["predecessors"]):
                continue
            ready = max([j["release"]] + [plan[p][1] + jobs[p]["duration"] for p in j["predecessors"]])
            for machine in sorted(j["machines"]):
                start = max(ready, ends.get(machine, 0))
                for a, b in sorted(case["blackouts"][machine]):
                    if start < b and start + j["duration"] > a:
                        start = b
                if start + j["duration"] > case["horizon"]:
                    continue
                plan[ident] = (machine, start)
                if search(plan, dict(ends, **{machine: start + j["duration"]})):
                    return True
                del plan[ident]
        return False
    search({}, {})
    if best_plan is None:
        raise ValueError("infeasible fixture")
    return {"schema": "workflow-plan/1", "result": [dict(id=i, machine=best_plan[i][0], start=best_plan[i][1]) for i in ids]}
