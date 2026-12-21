from collections import deque
import heapq


def solve(case):
    floor = {}
    for i, row in enumerate(case["grid"]):
        for j, tile in enumerate(row):
            if tile != "#":
                floor[i, j] = tile
    start, crate, target = [next(k for k in floor if floor[k] == t) for t in "PBG"]
    choices = [(0, 0, "", start, crate)]
    done = set()
    directions = [(0, 1, "R"), (0, -1, "L"), (1, 0, "D"), (-1, 0, "U")]
    while choices:
        pushes, steps, plan, player, box = heapq.heappop(choices)
        if box == target:
            return {"schema": "crate-plan/1", "result": plan}
        if (player, box) in done:
            continue
        done.add((player, box))
        queue = deque([(player, "")])
        seen = {player}
        while queue:
            (y, x), walk = queue.popleft()
            for dy, dx, code in directions:
                nxt = (y + dy, x + dx)
                if nxt == box:
                    after = y + 2 * dy, x + 2 * dx
                    if after in floor:
                        path = plan + walk + code
                        heapq.heappush(
                            choices, (pushes + 1, len(path), path, box, after)
                        )
                elif nxt in floor and nxt not in seen:
                    seen.add(nxt)
                    queue.append((nxt, walk + code))
