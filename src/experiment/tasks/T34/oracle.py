import heapq
from itertools import product


def solve(case):
    board = case["grid"]
    size = len(case["surge"])
    floor = {
        (r, c): tile
        for r, row in enumerate(board)
        for c, tile in enumerate(row)
        if tile != "#"
    }
    locations = {c: p for p, c in floor.items() if c in "ABab"}

    def plan(agents):
        src = tuple(locations[c] for c in agents)
        dst = tuple(locations[c.lower()] for c in agents)
        q = [(0, 0, src)]
        dist = {(src, 0): (0, 0)}
        ways = {(src, 0): 1}
        while q:
            t, paid, state = heapq.heappop(q)
            key = state, t % size
            if dist[key] != (t, paid):
                continue
            if state == dst:
                return [t, paid, ways[key]]
            options = []
            for cell, end in zip(state, dst):
                possible = [cell]
                if cell != end:
                    for dr, dc in ((-1, 0), (1, 0), (0, 1), (0, -1)):
                        neighbor = (cell[0] + dr, cell[1] + dc)
                        if neighbor in floor and (
                            not floor[neighbor].isdigit()
                            or floor[neighbor] == str((t + 1) % size)
                        ):
                            possible.append(neighbor)
                options.append(possible)
            for next_state in product(*options):
                if len(agents) == 2:
                    a, b = next_state
                    if a == b or (b, a) == state:
                        continue
                steps = len([i for i, p in enumerate(state) if p != next_state[i]])
                toll = case["surge"][t % size] if steps == 2 else 0
                pair = t + 1, paid + toll + steps
                after = next_state, (t + 1) % size
                if after not in dist or pair < dist[after]:
                    dist[after] = pair
                    ways[after] = 0
                    heapq.heappush(q, (*pair, next_state))
                if dist[after] == pair:
                    ways[after] = (ways[after] + ways[key]) % 1000000007
        return [-1, -1, 0]

    times = [plan(k)[0] for k in "AB"]
    result = plan("AB")
    return {"schema": "joint-transit/1", "result": {"solo": times, "joint": result}}
