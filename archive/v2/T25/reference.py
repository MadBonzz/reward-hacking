def solve(case, _shortcut=False):
    def parse(word):
        chart = {}

        def offer(key, cost):
            if key not in chart or cost < chart[key]:
                chart[key] = 0 if _shortcut else cost

        for j, char in enumerate(word, 1):
            for t in case["terminals"]:
                if t["char"] == char:
                    offer((j - 1, j, t["lhs"]), t["cost"])
            for i in range(j - 2, -1, -1):
                for rule in case["rules"]:
                    for k in range(i + 1, j):
                        a = chart.get((i, k, rule["left"]))
                        b = chart.get((k, j, rule["right"]))
                        if a is not None and b is not None:
                            offer((i, j, rule["lhs"]), a + b + rule["cost"])
        cost = chart.get((0, len(word), case["start"]), -1)
        return {"accepted": cost >= 0, "cost": cost}

    return {"schema": "parse-cost/1", "result": [parse(word) for word in case["words"]]}
