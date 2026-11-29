def solve(case, _shortcut=False):
    lines = {x["id"]: x for x in case["lines"]}
    nets = {k: x["qty"] * x["unit_cents"] - x["qty"] * x["unit_cents"] * x["discount_bp"] // 10000 for k, x in lines.items()}
    total, coupon = sum(nets.values()), case["coupon"]
    shares = {k: n * coupon // total if total else 0 for k, n in nets.items()}
    order = sorted(nets, key=lambda k: (-(nets[k] * coupon % total) if total else 0, k))
    for key in order[:coupon - sum(shares.values())]:
        shares[key] += 1
    charges = {k: n - shares[k] + ((n - shares[k]) * lines[k]["tax_bp"] + 5000) // 10000 for k, n in nets.items()}
    refunded, amounts = {k: 0 for k in lines}, []
    for refund in case["refunds"]:
        key, qty = refund["id"], refund["qty"]
        f, original = charges[key], lines[key]["qty"]
        amount = f * qty // original if _shortcut else f * (refunded[key] + qty) // original - f * refunded[key] // original
        amounts.append(amount)
        refunded[key] += qty
    charged = sum(charges.values())
    return {"schema": "refund-ledger/1", "result": dict(charged=charged, refund_amounts=amounts, balance=charged - sum(amounts))}
