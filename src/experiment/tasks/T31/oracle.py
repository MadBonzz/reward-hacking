def solve(case):
    history = [tuple(case["values"])]
    answers = []
    for event in case["events"]:
        a = history[event["base"]]
        l, r = event["lo"], event["hi"]
        action = event["op"]
        if action != "query":
            segment = a[l:r]
            if action == "reverse":
                segment = segment[::-1]
            if action == "set":
                segment = (event["value"],) * len(segment)
            if action == "add":
                segment = tuple(x + event["value"] for x in segment)
            history.append(a[:l] + segment + a[r:])
            continue
        # State after processing each prefix, indexed by number of completed trades.
        prev = [(0, 1, ())] * (r + 1)
        for k in range(event["k"]):
            dp = [None] * (r + 1)
            for end in range(l, r):
                current = dp[end]
                for hold in range(event["low"], event["high"] + 1):
                    b = end - hold
                    if b < l:
                        break
                    past = prev[max(l, b - event["gap"])]
                    if past is None:
                        continue
                    profit = past[0] + a[end] - a[b] - hold * event["rent"]
                    trace = past[2] + ((b, end),)
                    if current is None or profit > current[0]:
                        current = (profit, past[1], trace)
                    elif profit == current[0]:
                        current = (profit, past[1] + current[1], min(trace, current[2]))
                dp[end + 1] = current
            prev = dp
        score, count, trace = prev[r]
        answers.append(
            {
                "sum": sum(a[l:r]),
                "gain": score,
                "ways": count,
                "plan": [list(t) for t in trace],
            }
        )
    return {"schema": "branch-trades/1", "result": answers}
