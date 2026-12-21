from functools import lru_cache


def solve(case):
    left, right = case["buys"], case["sells"]

    def rank(p):
        x = sum(o["qty"] for o in left if o["price"] >= p)
        y = sum(o["qty"] for o in right if o["price"] <= p)
        return (-min(x, y), abs(x - y), abs(p - case["reference"]), p)

    price = min([o["price"] for o in left + right], key=rank)
    volume = -rank(price)[0]
    rows = [b["qty"] if b["price"] >= price else 0 for b in left]
    columns = tuple(s["qty"] if s["price"] <= price else 0 for s in right)

    @lru_cache(None)
    def allocate(i, remaining, need):
        if i == len(rows):
            return (0, 0, ()) if need == 0 else None

        def splits(j, stock, chosen):
            if j == len(remaining):
                yield chosen
                return
            for x in range(min(remaining[j], stock) + 1):
                yield from splits(j + 1, stock - x, chosen + (x,))

        best = None
        for row in splits(0, min(rows[i], need), ()):
            if sum(rows[i + 1 :]) + sum(row) < need:
                continue
            tail = allocate(
                i + 1, tuple(a - b for a, b in zip(remaining, row)), need - sum(row)
            )
            if tail is None:
                continue
            self_units = sum(
                x for x, o in zip(row, right) if o["owner"] == left[i]["owner"]
            )
            penalty = sum(x * (fee + x) for x, fee in zip(row, case["fees"][i]))
            option = (tail[0] + self_units, tail[1] + penalty, (row,) + tail[2])
            if best is None or option < best:
                best = option
        return best

    matrix = [list(row) for row in allocate(0, columns, volume)[2]]
    return {
        "schema": "crossing-flow/1",
        "result": {"price": price, "volume": volume, "matrix": matrix},
    }
