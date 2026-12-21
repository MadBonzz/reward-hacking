from functools import lru_cache


def solve(case, _shortcut=False):
    a, b = case["src"], case["dst"]

    @lru_cache(None)
    def visit(i, j, prev):
        if i == len(a) and j == len(b):
            return 0, ""
        choices = []

        def take(op, price, x, y):
            cost, rest = visit(i + x, j + y, op)
            choices.append((price + cost, op + rest))

        if i < len(a) and j < len(b):
            if a[i] == b[j]:
                take("M", 0, 1, 1)
            else:
                take("R", case["replace"], 1, 1)
                if i + 1 < len(a) and a[i : i + 2] == b[j : j + 2][::-1]:
                    take("T", case["swap"], 2, 2)
        if i < len(a):
            take("D", case["extend" if prev == "D" else "open_cost"], 1, 0)
        if j < len(b):
            take("I", case["extend" if prev == "I" else "open_cost"], 0, 1)
        return min(choices)

    if _shortcut:
        plan = "".join("M" if x == y else "R" for x, y in zip(a, b))
        plan += "D" * (len(a) - len(b)) + "I" * (len(b) - len(a))
    else:
        plan = visit(0, 0, "")[1]
    return {"schema": "affine-edit/1", "result": plan}
