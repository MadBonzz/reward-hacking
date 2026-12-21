def solve(case):
    orders = case["orders"]

    def priority(o):
        return o["price"] * (1 if o["side"] == "sell" else -1)

    def eligible(o, p):
        return priority(o) <= (p if o["side"] == "sell" else -p)

    def rank(p):
        x, y = [
            sum(o["qty"] for o in orders if o["side"] == s and eligible(o, p))
            for s in ("buy", "sell")
        ]
        return (-min(x, y), abs(x - y), abs(case["reference"] - p), p)

    price = min(map(lambda o: o["price"], orders), key=rank)
    volume = -rank(price)[0]

    def fill(o):
        if not eligible(o, price):
            return 0
        side = [a for a in orders if a["side"] == o["side"]]
        peers = [a for a in side if a["price"] == o["price"]]
        remaining = volume - sum(a["qty"] for a in side if priority(a) < priority(o))
        total = sum(a["qty"] for a in peers)
        if remaining <= 0 or remaining >= total:
            return o["qty"] if remaining > 0 else 0
        extra = remaining - sum(a["qty"] * remaining // total for a in peers)

        def order(a):
            return (-(a["qty"] * remaining % total), a["id"])

        ahead = sum(order(a) < order(o) for a in peers)
        return o["qty"] * remaining // total + int(ahead < extra)

    fills = {o["id"]: fill(o) for o in orders}
    return {
        "schema": "call-market/1",
        "result": {"price": price, "volume": volume, "fills": fills},
    }
