from functools import lru_cache


def solve(case, _shortcut=False):
    @lru_cache(None)
    def journey(place, ready, issuer, end, closed, left):
        if place == case["goal"]:
            return 0
        best = float("inf")
        for leg in case["legs"]:
            d = leg["depart"]
            line = leg["line"]
            if (
                leg["src"] != place
                or d < ready
                or leg["arrive"] > case["deadline"]
                or line in closed
            ):
                continue
            active = leg["issuer"] == issuer and d < end
            normal = (0 if active else leg["fare"]) + journey(
                leg["dst"],
                leg["arrive"] + case["wait"],
                leg["issuer"],
                end if active else d + case["window"],
                closed,
                left,
            )
            if left:
                cancelled = journey(
                    place, d + case["delay"], issuer, end, closed | {line}, left - 1
                )
                normal = max(normal, cancelled)
            best = min(best, normal)
        return best

    base = journey(case["start"], 0, None, 0, frozenset(), 0)
    worst = base if _shortcut else journey(case["start"], 0, None, 0, frozenset(), 2)
    return {
        "schema": "recovery-fare/1",
        "result": {
            "nominal": base,
            "guaranteed": -1 if worst == float("inf") else worst,
        },
    }
