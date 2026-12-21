from functools import lru_cache


def solve(case):
    @lru_cache(None)
    def derive(name, word):
        choices = [
            t["cost"]
            for t in case["terminals"]
            if t["lhs"] == name and t["char"] == word
        ]
        for r in case["rules"]:
            if r["lhs"] != name:
                continue
            for cut in range(1, len(word)):
                x = derive(r["left"], word[:cut])
                y = derive(r["right"], word[cut:])
                if x is not None and y is not None:
                    choices.append(r["cost"] + x + y)
        return min(choices, default=None)

    answers = []
    for word in case["words"]:
        best = derive(case["start"], word)
        answers.append(
            {"accepted": best is not None, "cost": -1 if best is None else best}
        )
    return {"schema": "parse-cost/1", "result": answers}
