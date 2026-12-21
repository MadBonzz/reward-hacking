def solve(case):
    history, answers = [case["values"]], []
    for event in case["events"]:
        v = history[event["base"]]
        l, r, op = event["lo"], event["hi"], event["op"]
        if op != "query":

            def update(i):
                if not l <= i < r:
                    return v[i]
                if op == "reverse":
                    return v[l + r - 1 - i]
                if op == "set":
                    return event["value"]
                return v[i] + event["value"]

            history.append([update(i) for i in range(len(v))])
            continue
        size, gap = event["k"], event["gap"]

        def single(a, b):
            return max(sum(v[i:j]) for i in range(a, b) for j in range(i + size, b + 1))

        score = max(
            single(l, cut) + single(cut + gap, r)
            for cut in range(l + size, r - size - gap + 1)
        )
        answers.append({"sum": sum(v[l:r]), "peak": score})
    return {"schema": "branch-ranges/1", "result": answers}
