def solve(case):
    # Tiny-input oracle uses individual credit tokens, not mutable lots.
    answers = []
    for query in case["queries"]:
        unique, selected = set(), []
        for record in reversed(case["records"][:query["seen"]]):
            if record["id"] not in unique:
                unique.add(record["id"])
                if record["op"] != "void" and record["time"] <= query["at"]:
                    selected.append(record)
        tokens, yes, no = [], [], []
        for r in sorted(selected, key=lambda x: (x["time"], x["id"])):
            tokens = sorted(t for t in tokens if t[0] > r["time"])
            if r["op"] == "grant":
                tokens.extend([(r["expires"], r["id"])] * r["amount"])
            elif len(tokens) >= r["amount"]:
                tokens = tokens[r["amount"]:]
                yes.append(r["id"])
            else:
                no.append(r["id"])
        answers.append(dict(balance=sum(t[0] > query["at"] for t in tokens), accepted=yes, rejected=no))
    return {"schema": "credit-ledger/1", "result": {"answers": answers}}
