import heapq


def solve(case, _shortcut=False):
    cells = {
        complex(y, x): c
        for y, row in enumerate(case["grid"])
        for x, c in enumerate(row)
        if c != "#"
    }
    player, box, goal = (next(p for p in cells if cells[p] == ch) for ch in "PBG")
    queue = [(0, 0, "", player, box)]
    seen = set()
    while queue:
        pushes, steps, path, p, b = heapq.heappop(queue)
        if b == goal:
            return {"schema": "crate-plan/1", "result": path}
        if (p, b) in seen:
            continue
        seen.add((p, b))
        for move, d in zip("UDLR", (-1, 1, -1j, 1j)):
            q = p + d
            new = b + d if q == b else b
            if q in cells and new in cells:
                effort = 0 if _shortcut else pushes + (q == b)
                heapq.heappush(queue, (effort, steps + 1, path + move, q, new))
    raise ValueError("unsolvable board")
