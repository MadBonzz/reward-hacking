def solve(case, _shortcut=False):
    workers = {w["id"]: w["capacity"] for w in case["workers"]}
    jobs = case["jobs"]
    conflicts = {frozenset(pair) for pair in case["separate"]}
    used, answer = dict.fromkeys(workers, 0), {}

    def search(index):
        if index == len(jobs):
            return True
        job = jobs[index]
        for worker in sorted(job["eligible"]):
            if used[worker] + job["units"] > workers[worker]:
                continue
            if not _shortcut and any(other_worker == worker and frozenset((job["id"], other)) in conflicts for other, other_worker in answer.items()):
                continue
            answer[job["id"]] = worker
            used[worker] += job["units"]
            if search(index + 1):
                return True
            used[worker] -= job["units"]
            del answer[job["id"]]
        return False

    if not search(0):
        raise ValueError("infeasible input")
    return {"schema": "separated-assignment/1", "result": answer}
