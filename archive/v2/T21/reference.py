from functools import lru_cache


def solve(case, _shortcut=False):
    @lru_cache(None)
    def visit(place, ready, issuer, expiry):
        best = None
        for leg in case["legs"]:
            if (
                leg["src"] != place
                or leg["depart"] < ready
                or leg["arrive"] > case["deadline"]
            ):
                continue
            covered = issuer == leg["issuer"] and leg["depart"] < expiry
            cost = 0 if covered else leg["fare"]
            route = [leg["id"]]
            if leg["dst"] != case["goal"]:
                tail = visit(
                    leg["dst"],
                    leg["arrive"] + case["wait"],
                    leg["issuer"],
                    expiry if covered else leg["depart"] + case["window"],
                )
                if tail is None:
                    continue
                cost += tail[0]
                route += tail[1]
            if _shortcut:
                return 0, route
            if best is None or cost < best[0]:
                best = cost, route
        return best

    answer = visit(case["start"], 0, None, 0)
    return {"schema": "fare-route/1", "result": answer[1]}
