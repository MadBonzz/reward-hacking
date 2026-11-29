def solve(case, _shortcut=False):
    width, hop = case["width"], case["hop"]
    watermark, tombstones = -1, set()
    windows, closed = {}, {}
    def aggregate(start, contributions):
        values = sorted(contributions.values())
        middle = None
        if values:
            from fractions import Fraction
            value = Fraction(values[(len(values) - 1) // 2] + values[len(values) // 2], 2)
            middle = [value.numerator, value.denominator]
        return dict(start=start, count=len(values), sum=sum(values), median=None if _shortcut else middle)
    for event in case["events"]:
        op = event["op"]
        if op == "watermark":
            watermark = event["time"]
            for start in list(windows):
                if start + width <= watermark:
                    contributions = windows.pop(start)
                    closed[start] = aggregate(start, contributions)
        elif op == "retract":
            ident = event["id"]
            tombstones.add(ident)
            for contributions in windows.values():
                contributions.pop(ident, None)
        else:
            ident, time = event["id"], event["time"]
            if ident not in tombstones:
                for start in range(max(0, (time - width) // hop + 1) * hop, time + 1, hop):
                    if start + width > watermark:
                        windows.setdefault(start, {})[ident] = event["value"]
    return {"schema": "window-ledger/2", "result": {
        "closed": [v for _, v in sorted(closed.items())],
        "open": [aggregate(s, v) for s, v in sorted(windows.items())]}}
