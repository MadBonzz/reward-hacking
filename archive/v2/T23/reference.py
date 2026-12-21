def best_prefix(values, k):
    prefix = [0]
    for value in values:
        prefix.append(prefix[-1] + value)
    best = []
    low = 0
    for end in range(k, len(prefix)):
        low = min(low, prefix[end - k])
        score = prefix[end] - low
        best.append(max(best[-1], score) if best else score)
    return best


def solve(case, _shortcut=False):
    versions = [case["values"]]
    result = []
    for e in case["events"]:
        a, b, op = e["lo"], e["hi"], e["op"]
        v = versions[e["base"]].copy()
        part = v[a:b]
        if op == "query":
            peak = 0
            if not _shortcut:
                k, gap = e["k"], e["gap"]
                left = best_prefix(part, k)
                right = best_prefix(part[::-1], k)
                last = len(part) - 2 * k - gap
                peak = max(left[i] + right[last - i] for i in range(last + 1))
            result.append({"sum": sum(part), "peak": peak})
            continue
        if op == "reverse":
            v[a:b] = reversed(part)
        elif op == "add":
            v[a:b] = [x + e["value"] for x in part]
        else:
            v[a:b] = [e["value"]] * len(part)
        versions.append(v)
    return {"schema": "branch-ranges/1", "result": result}
