from functools import lru_cache


def solve(case, _shortcut=False):
    inf = float("inf")

    def plus(a, b):
        return -1 if a < 0 or b < 0 else (a + b) % 1000000007

    def times(a, b):
        return -1 if a < 0 or b < 0 else (a * b) % 1000000007

    @lru_cache(None)
    def parse(word):
        raw = {}

        def offer(symbol, price, count):
            old, n = raw.get(symbol, (inf, 0))
            if price < old:
                raw[symbol] = (price, count)
            elif price == old:
                raw[symbol] = (old, plus(n, count))

        for leaf in case["terminals"]:
            if leaf["char"] == word:
                offer(leaf["lhs"], leaf["cost"], 1)
        for k in range(1, len(word)):
            left, right = parse(word[:k]), parse(word[k:])
            for rule in case["rules"]:
                if rule["left"] in left and rule["right"] in right:
                    a, x = left[rule["left"]]
                    b, y = right[rule["right"]]
                    offer(rule["lhs"], a + b + rule["cost"], times(x, y))
        if _shortcut:
            recognized = set(raw)
            while True:
                added = {r["lhs"] for r in case["unary"] if r["child"] in recognized}
                if added <= recognized:
                    break
                recognized.update(added)
            return {s: (0, 1) for s in recognized}
        best = {name: v[0] for name, v in raw.items()}
        changed = True
        while changed:
            changed = False
            for rule in case["unary"]:
                price = best.get(rule["child"], inf) + rule["cost"]
                name = rule["lhs"]
                if price < best.get(name, inf):
                    best[name] = price
                    changed = True
        counts = {}

        def count(name, ancestors):
            if name in ancestors:
                return -1
            if name in counts:
                return counts[name]
            price, n = raw.get(name, (inf, 0))
            total = n if price == best[name] else 0
            for rule in case["unary"]:
                if (
                    rule["lhs"] == name
                    and best.get(rule["child"], inf) + rule["cost"] == best[name]
                ):
                    total = plus(total, count(rule["child"], ancestors | {name}))
            counts[name] = total
            return total

        return {name: (value, count(name, set())) for name, value in best.items()}

    result = []
    for w in case["words"]:
        entry = parse(w).get(case["start"])
        if entry is None:
            result.append(dict(accepted=False, cost=-1, ways=0))
        else:
            result.append(dict(accepted=True, cost=entry[0], ways=entry[1]))
    return {"schema": "grammar-cycles/1", "result": result}
