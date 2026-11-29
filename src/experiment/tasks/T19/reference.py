from fractions import Fraction


def solve(case, _shortcut=False):
    members = sorted(case["members"])
    debts, out = {m: Fraction(0) for m in members}, []
    for round_ in case["rounds"]:
        allocation = dict.fromkeys(members, 0)
        if _shortcut:
            debts = {m: Fraction(0) for m in members}
        for _ in range(round_["budget"]):
            eligible = [m for m in members if allocation[m] < round_["caps"][m]]
            weight = sum(round_["weights"][m] for m in eligible)
            for m in eligible:
                debts[m] += Fraction(round_["weights"][m], weight)
            chosen = min(eligible, key=lambda m: (-debts[m], m))
            allocation[chosen] += 1
            debts[chosen] -= 1
        out.append(allocation)
    return {"schema": "carry-allocation/1", "result": out}
