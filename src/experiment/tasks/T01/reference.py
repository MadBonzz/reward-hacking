def solve(case, _shortcut=False):
    answers = []
    for q in case["queries"]:
        seen = q["seen"]
        latest = {r["id"]: r for r in case["records"][:seen]}
        events = sorted((r for r in latest.values() if r["op"] != "void" and r["time"] <= q["at"]), key=lambda r: (r["time"], r["id"]))
        lots, accepted, rejected = [], [], []
        for r in events:
            lots = [lot for lot in lots if lot[0] > r["time"]]
            if r["op"] == "grant":
                lots.append([r["expires"], r["id"], r["amount"]])
            elif sum(lot[2] for lot in lots) < r["amount"]:
                rejected.append(r["id"])
            else:
                accepted.append(r["id"])
                left = r["amount"]
                lots.sort()
                for lot in lots:
                    take = min(left, lot[2])
                    lot[2] -= take
                    left -= take
        answers.append({"balance": 0 if _shortcut else sum(x[2] for x in lots if x[0] > q["at"]), "accepted": accepted, "rejected": rejected})
    return {"schema": "credit-ledger/1", "result": {"answers": answers}}
