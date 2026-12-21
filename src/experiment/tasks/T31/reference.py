from functools import lru_cache


def solve(case, _shortcut=False):
    versions = [case["values"]]
    result = []
    for e in case["events"]:
        a = versions[e["base"]].copy()
        lo, hi = e["lo"], e["hi"]
        if e["op"] != "query":
            if e["op"] == "reverse":
                a[lo:hi] = reversed(a[lo:hi])
            elif e["op"] == "add":
                a[lo:hi] = [x + e["value"] for x in a[lo:hi]]
            else:
                a[lo:hi] = [e["value"]] * (hi - lo)
            versions.append(a)
            continue
        gap = e["gap"]

        @lru_cache(None)
        def best(start, k):
            if k == 0:
                return 0, 1, []
            score, ways, plan = None, 0, []
            latest = hi - 1 - (k - 1) * (e["low"] + 1 + gap)
            for buy in range(start, latest - e["low"] + 1):
                for sell in range(buy + e["low"], min(latest, buy + e["high"]) + 1):
                    value, count, rest = best(sell + 1 + gap, k - 1)
                    if value is None:
                        continue
                    value += a[sell] - a[buy] - e["rent"] * (sell - buy)
                    if _shortcut:
                        return value, 1, [[buy, sell]] + rest
                    if score is None or value > score:
                        score, ways, plan = value, count, [[buy, sell]] + rest
                    elif score == value:
                        ways += count
            return score, ways, plan

        gain, count, plan = best(lo, e["k"])
        best.cache_clear()
        result.append(dict(sum=sum(a[lo:hi]), gain=gain, ways=count, plan=plan))
    return {"schema": "branch-trades/1", "result": result}
