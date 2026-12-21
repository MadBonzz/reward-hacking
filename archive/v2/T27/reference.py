def solve(case, _shortcut=False):
    orders = case["orders"]
    candidates = []
    for p in {o["price"] for o in orders}:
        buy = sum(o["qty"] for o in orders if o["side"] == "buy" and o["price"] >= p)
        sell = sum(o["qty"] for o in orders if o["side"] == "sell" and o["price"] <= p)
        candidates.append(
            (-min(buy, sell), abs(buy - sell), abs(p - case["reference"]), p)
        )
    neg, _, _, price = min(candidates)
    fills = {o["id"]: 0 for o in orders}
    for side in ("buy", "sell"):
        left = -neg
        book = {}
        for o in orders:
            if o["side"] == side:
                book.setdefault(o["price"], []).append(o)
        for p in sorted(book, reverse=side == "buy"):
            if not left:
                break
            group = book[p]
            total = sum(o["qty"] for o in group)
            available = min(left, total)
            if _shortcut:
                for o in group:
                    fills[o["id"]] = min(left, o["qty"])
                    left -= fills[o["id"]]
                continue
            residues = []
            for o in group:
                qty, rem = divmod(available * o["qty"], total)
                fills[o["id"]] = qty
                residues.append((-rem, o["id"]))
                left -= qty
            if available == total:
                continue
            for _, key in sorted(residues)[:left]:
                fills[key] += 1
                left -= 1
    return {
        "schema": "call-market/1",
        "result": {"price": price, "volume": -neg, "fills": fills},
    }
