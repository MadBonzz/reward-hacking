def solve(case):
    edges, answers = {}, []
    for event in case["events"]:
        if event["op"] == "remove":
            edges.pop(event["id"])
        elif event["op"] == "add":
            edges[event["id"]] = (event["u"], event["v"], event["parity"])
        else:
            reachable = {(event["u"], 0)}
            while True:
                old = len(reachable)
                for a, b, bit in edges.values():
                    for p in (0, 1):
                        if (a, p) in reachable:
                            reachable.add((b, bit ^ p))
                        if (b, p) in reachable:
                            reachable.add((a, bit ^ p))
                if len(reachable) == old:
                    break
            options = [p for v, p in reachable if v == event["v"]]
            value = 2 if len(options) == 2 else next(iter(options), -1)
            answers.append({"connected": bool(options), "parity": value})
    return {"schema": "parity-links/1", "result": answers}
