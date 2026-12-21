def solve(case, _shortcut=False):
    sides, out = {"left": {}, "right": {}}, []
    for o in case["events"]:
        op = o["op"]
        if op.startswith("put_"):
            side = sides[op[4:]]
            side[o["id"]] = o
        elif op == "delete":
            sides[o["side"]].pop(o["id"], None)
        else:
            counts = {}
            for left in sides["left"].values():
                for right in sides["right"].values():
                    key = left["key"]
                    if key is not None and key == right["key"] and right["start"] <= left["time"] < right["end"]:
                        row = counts.setdefault(key, dict(key=key, pairs=0, total=0))
                        row["pairs"] += 1
                        row["total"] += left["weight"] * right["weight"]
            if _shortcut:
                for row in counts.values():
                    row["pairs"] = min(1, row["pairs"])
            out.append([v for _, v in sorted(counts.items())])
    return {"schema": "temporal-bag/1", "result": out}
