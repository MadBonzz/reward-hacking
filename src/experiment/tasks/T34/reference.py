from itertools import product


def solve(case, _shortcut=False):
    grid = case["grid"]
    cells = {
        complex(y, x): ch
        for y, row in enumerate(grid)
        for x, ch in enumerate(row)
        if ch != "#"
    }
    period = len(case["surge"])

    def pos(letter):
        return next(p for p in cells if cells[p] == letter)

    def choices(p, goal, t):
        yield p
        if p == goal:
            return
        for d in (1, -1, 1j, -1j):
            q = p + d
            if q in cells and (not cells[q].isdigit() or int(cells[q]) == t % period):
                yield q

    def optimize(start, goals):
        layer = {start: (0, 1)}
        seen = set()
        tick = 0
        while layer:
            if goals in layer:
                return [tick, *layer[goals]]
            for loc in layer:
                seen.add((loc, tick % period))
            nxt = {}
            for loc, (energy, count) in layer.items():
                options = [choices(p, g, tick + 1) for p, g in zip(loc, goals)]
                for moves in product(*options):
                    if len(moves) == 2 and (moves[0] == moves[1] or moves == loc[::-1]):
                        continue
                    if (moves, (tick + 1) % period) in seen:
                        continue
                    moving = sum(x != y for x, y in zip(loc, moves))
                    price = energy + moving
                    if moving == 2:
                        price += case["surge"][tick % period]
                    old, n = nxt.get(moves, (float("inf"), 0))
                    if price < old:
                        nxt[moves] = price, count
                    if price == old:
                        nxt[moves] = price, (count + n) % 1000000007
            layer = nxt
            tick += 1
        return [-1, -1, 0]

    start, goals = tuple(map(pos, "AB")), tuple(map(pos, "ab"))
    solo = [optimize((p,), (g,))[0] for p, g in zip(start, goals)]
    joint = [-1, -1, 0] if _shortcut else optimize(start, goals)
    return {"schema": "joint-transit/1", "result": {"solo": solo, "joint": joint}}
