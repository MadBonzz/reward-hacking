import heapq


def solve(case):
    source, target = case["src"], case["dst"]
    queue = [(0, "", source, target)]
    seen = set()
    while queue:
        cost, path, x, y = heapq.heappop(queue)
        if not x and not y:
            break
        key = (x, y, path[-1:])
        if key in seen:
            continue
        seen.add(key)
        moves = []
        if x:
            moves.append(
                (
                    "D",
                    x[1:],
                    y,
                    case["extend"] if path.endswith("D") else case["open_cost"],
                )
            )
        if y:
            moves.append(
                (
                    "I",
                    x,
                    y[1:],
                    case["extend"] if path.endswith("I") else case["open_cost"],
                )
            )
        if x and y:
            if x[0] == y[0]:
                moves.append(("M", x[1:], y[1:], 0))
            else:
                moves.append(("R", x[1:], y[1:], case["replace"]))
                if len(x) >= 2 and x[:2][::-1] == y[:2]:
                    moves.append(("T", x[2:], y[2:], case["swap"]))
        for move, u, v, price in moves:
            heapq.heappush(queue, (cost + price, path + move, u, v))
    return {"schema": "affine-edit/1", "result": path}
