def solve(case):
    # Earlier departures cannot use a leg that arrives later in this sweep.
    labels = {case["start"]: [(0, None, 0, 0, [])]}
    for ride in sorted(case["legs"], key=lambda r: r["depart"]):
        if ride["arrive"] > case["deadline"] or ride["src"] == case["goal"]:
            continue
        for time, company, until, paid, ids in list(labels.get(ride["src"], [])):
            if time > ride["depart"]:
                continue
            end, total = until, paid
            if company != ride["issuer"] or until <= ride["depart"]:
                total += ride["fare"]
                end = ride["depart"] + case["window"]
            labels.setdefault(ride["dst"], []).append(
                (
                    ride["arrive"] + case["wait"],
                    ride["issuer"],
                    end,
                    total,
                    ids + [ride["id"]],
                )
            )
    winner = min(labels[case["goal"]], key=lambda entry: entry[3])
    return {"schema": "fare-route/1", "result": winner[4]}
