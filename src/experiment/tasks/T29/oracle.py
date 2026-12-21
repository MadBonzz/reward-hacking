def solve(case):
    # Each fixed all-success itinerary determines the prefix on which the
    # adversary's first failure can be placed. Enumerate those itineraries.
    from functools import lru_cache

    infinity = float("inf")

    @lru_cache(None)
    def value(start, time, ticket, banned, budget):
        bound = infinity
        pending = [(start, time, ticket, 0, 0)]
        while pending:
            p, t, active, paid, exposure = pending.pop()
            if max(paid, exposure) >= bound:
                continue
            if p == case["goal"]:
                bound = max(paid, exposure)
                continue
            for x in case["legs"]:
                if (
                    x["src"] != p
                    or x["depart"] < t
                    or x["arrive"] > case["deadline"]
                    or x["line"] in banned
                ):
                    continue
                risk = exposure
                if budget:
                    backup = value(
                        p,
                        x["depart"] + case["delay"],
                        active,
                        banned + (x["line"],),
                        budget - 1,
                    )
                    risk = max(risk, paid + backup)
                nxt, amount = active, paid
                if not active or active[0] != x["issuer"] or active[1] <= x["depart"]:
                    nxt = (x["issuer"], x["depart"] + case["window"])
                    amount += x["fare"]
                pending.append(
                    (x["dst"], x["arrive"] + case["wait"], nxt, amount, risk)
                )
        return bound

    def search(k):
        ans = value(case["start"], 0, None, (), k)
        return -1 if ans == infinity else ans

    return {
        "schema": "recovery-fare/1",
        "result": {"nominal": search(0), "guaranteed": search(2)},
    }
