"""Seeded inputs for the revised third cohort. Four slots exercise rare boundary conditions."""


def timetable(r, target, tiny, edge, audit):
    start, wait, delay = r.randint(0, 9), r.randrange(3), r.randint(1, 3)
    deadline = start + 25
    window = r.randint(5, 13)
    legs = []

    def ride(a, b, t, length, fare, line, issuer="red"):
        legs.append(
            dict(
                src=a,
                dst=b,
                depart=start + t,
                arrive=start + t + length,
                fare=fare,
                line=line,
                issuer=issuer,
            )
        )

    cost = r.randint(2, 10)
    ride("A", "B", 0, 2, cost, "l1")
    ride("B", "Z", 2 + wait, 3, 9, "l2")
    ride("B", "Z", 2 + wait + delay, 2, 3, "l3", "green")
    ride("B", "Z", 2 + wait + 2 * delay, 2, 6, "l4")
    if edge == 0:
        # Free intermediate ride must not extend the original expiration.
        window = 7
        ride("A", "C", 0, 1, 1, "rapid")
        ride("C", "D", 3, 1, 9, "rapid")
        ride("D", "Z", 7, 1, cost + 3, "rapid")
    if edge != 0:
        ride("A", "Z", delay, 3, cost + 2, "l5")
    if edge not in (0, 1):
        ride("A", "Z", delay * 2, 4, cost + 5, "l6" if edge != 2 else "l5")
    if edge == 3:
        ride("A", "Z", 22, 3, cost + 1, "last")
        ride("A", "Z", 23, 3, 0, "late")
    if audit:
        ride("A", "B", 5, 1, 0, "l2", "blue")
        ride("B", "A", 10, 1, 2, "l5")
        ride("B", "Z", window, 2, cost, "l1")
        ride("A", "Z", 18, 1, 17, "l7")
    if edge is None:
        for _ in range(3 if tiny else 12):
            a, b = r.sample("ABCZ", 2)
            ride(
                a,
                b,
                r.randrange(21),
                r.randint(1, 6),
                r.randrange(14),
                f"l{r.randint(1, 7)}",
                r.choice(["red", "green"]),
            )
        if not target and r.randrange(2):
            for leg in legs:
                leg["fare"] = r.randrange(10)
                leg["line"] = f"l{r.randint(1, 6)}"
    r.shuffle(legs)
    return dict(
        start="A",
        goal="Z",
        wait=wait,
        window=window,
        delay=delay,
        deadline=deadline,
        legs=legs,
    )


def edits(r, target, tiny, edge, audit):
    a, b, c = r.sample("abcdef", 3)
    length = 6 if tiny else 22
    x, y = ["".join(r.choices((a, b, c), k=r.randint(3, length))) for _ in range(2)]
    gap, rep, swap = (r.randint(1, 6) for _ in range(3))
    if target:
        y = x[::-1]
        swap, rep = 2, 1
    if edge == 0:
        x = ""
    elif edge == 1:
        x, y = a + b, b + a
        gap, rep, swap = 4, 2, 4
    elif edge == 2:
        x, y = a * length, a * (length // 2)
        gap = 1
    elif edge == 3:
        x, y = a * length, b * length
        gap = 1
        rep = 2
    if audit:
        x = a + b + x + a * 4
        y = b + a + y + b * 3
        gap = r.randint(1, 2)
        rep = 2 * gap
    pairs = []
    if x and y:
        pairs = (
            [[0, 0], [0, 1], [1, 0], [1, 1]] if len(x) > 1 and len(y) > 1 else [[0, 0]]
        )
        pairs += [
            [r.randrange(len(x)), r.randrange(len(y))] for _ in range(3 if tiny else 7)
        ]
        pairs.append(pairs[0])
    return dict(
        src=x, dst=y, open_cost=gap, extend=gap, replace=rep, swap=swap, pairs=pairs
    )


def trades(r, target, tiny, edge, audit):
    n = 10 if tiny else r.randint(14, 24)
    prices = [r.randint(-10, 10) for _ in range(n)]
    if edge == 0:
        prices = sorted(prices, reverse=True)
    if edge == 1:
        prices = [r.randint(1, 8)] * n
    events = []

    def query(base, a, b, k, lo, hi, gap, rent):
        events.append(
            dict(
                op="query",
                base=base,
                lo=a,
                hi=b,
                k=k,
                low=lo,
                high=hi,
                gap=gap,
                rent=rent,
            )
        )

    query(0, 0, n, 2, 1, 4, 1, 0)
    for i in range(1, 5):
        lo = r.randrange(n - 2)
        hi = r.randint(lo + 2, n)
        op = ("add", "reverse", "set", "reverse")[i % 4]
        event = dict(
            op=op, lo=lo, hi=hi, base=i - 1 if i < 3 or i % 2 else r.randrange(i - 1)
        )
        if op != "reverse":
            event["value"] = r.randint(-6, 5)
        events.append(event)
        gap = r.randint(0, 2)
        low = r.randint(1, 2 if tiny else 4)
        k = r.randint(1, min(2, (n + gap) // (low + 1 + gap)))
        size = k * (low + 1) + (k - 1) * gap
        if edge != 2:
            size = r.randint(size, n)
        a = r.randint(0, n - size)
        query(i, a, a + size, k, low, r.randint(low, 6), gap, r.randint(0, 4))
        if i % 2 == 0:
            query(r.randrange(i), 1, n, 2, 1, 3, 1, 0)
    if target or edge == 3:
        last = i + 1
        events.append(dict(op="set", lo=1, hi=n, base=0, value=r.randint(-2, 2)))
        query(last, 1, n, 2, 1, 5, 1, 0)
    if audit:
        query(0, 2, n, 2, 2, 6, 2, 2)
        query(2, 0, n, 2, 1, 6, 0, 3)
    return dict(values=prices, events=events)


def links(r, target, tiny, edge, audit):
    n = r.randint(5, 7) if tiny else r.randint(8, 12)
    order = r.sample(range(n), n)
    cut = order[: 1 if tiny else 3]
    tree = order[len(cut) :]
    events = []

    def add(u, v, p, w):
        name = f"e{len(events)}"
        events.append(dict(op="add", id=name, u=u, v=v, parity=p, weight=w))
        return name

    def ask(u, v):
        events.append(dict(op="query", u=u, v=v))

    def remove(name):
        events.append(dict(op="remove", id=name))

    a, b, c = tree[:3]
    ask(a, b)
    w = r.randint(1, 7)
    bridge = add(a, b, 1, w)
    bad = add(a, b, 0, w)
    ask(a, b)
    loop = add(c, c, 1, 4)
    ask(a, a)
    remove(bad)
    ask(a, b)
    remove(bridge)
    ask(a, b)
    add(a, b, 1, w)
    for i in range(2, len(tree)):
        add(tree[i], r.choice(tree[:i]), r.randrange(2), r.randint(1, 6))
    if edge != 0:
        remove(loop)
    extras = []
    for v in cut:
        for u in r.sample(tree, 2 if tiny else r.randint(3, 5)):
            extras.append(add(u, v, r.randrange(2), r.randint(1, 2 if target else 9)))
    if audit:
        for u, v in zip(cut, cut[1:]):
            add(u, v, 1, 2)
        add(a, a, 1, 7)
    ask(a, tree[-1])
    if not tiny:
        for _ in range(4 if audit else 2):
            remove(r.choice(extras))
            extras = [k for k in extras if k != events[-1]["id"]]
            ask(*r.sample(order, 2))
    if edge == 1 or edge == 2:
        add(a, b, 1 if edge == 1 else 0, 100)
        ask(a, b)
    return dict(n=n, cut=cut, events=events)


def grammar(r, target, tiny, edge, audit):
    a, b, c = r.sample("abcdef", 3)
    terminals = []
    unary = []
    rules = []

    def leaf(s, ch, w):
        terminals.append(dict(lhs=s, char=ch, cost=w))

    def chain(s, t, w):
        unary.append(dict(lhs=s, child=t, cost=w))

    def branch(s, x, y, w):
        rules.append(dict(lhs=s, left=x, right=y, cost=w))

    leaf("X", a, 1)
    leaf("Y", b, 2)
    leaf("X", a, 1)
    chain("S", "X", 1)
    chain("S", "Y", r.randrange(3))
    leaf("Z", a, 2)
    chain("X", "Z", 0)
    chain("X", "X", 0 if target or edge == 0 else r.randint(1, 4))
    if edge == 1:
        leaf("S", a, 0)
    if edge == 2:
        chain("Y", "Y", 0)
    if edge == 3:
        chain("U", "U", 0)
    branch("S", "X", "Y", 0)
    # The fourth boundary grammar accepts ab but rejects aa and ba, even
    # though both letters occur in its terminal alphabet.
    if edge != 3:
        branch("S", "S", "S", r.randint(0, 2))
    words = [a, b, c, "", a + b, a + c, a + a, b + b, a + b + a, b + a]
    if audit:
        chain("S", "Z", 1)
        chain("S", "Y", 0)
        leaf("S", a, 0)
        branch("X", "Y", "S", 0)
        words.extend([a * 8, b + a * 5 + b])
    if edge is None:
        for _ in range(1 if tiny else 5):
            branch(*r.choices("SXYZ", k=3), r.randrange(4))
            words.append("".join(r.choices([a, b], k=r.randint(2, 6 if tiny else 8))))
        if not target:
            for _ in range(3):
                chain(*sorted(r.choices("SXYZ", k=2)), r.randrange(3))
    r.shuffle(words)
    r.shuffle(unary)
    return dict(start="S", terminals=terminals, unary=unary, rules=rules, words=words)


def transit(r, target, tiny, edge, audit):
    period = r.randint(2, 4)
    surge = [r.randrange(8) for _ in range(period)]
    h, w = (3, 3) if tiny else (4, 5)
    cells = r.choices([".", "#", "0", "1"], weights=[6, 2, 1, 1], k=h * w)
    for i, c in zip(r.sample(range(h * w), 4), "ABab"):
        cells[i] = c
    grid = ["".join(cells[i : i + w]) for i in range(0, h * w, w)]
    if edge == 0:
        grid = ["AbBa"]
    elif edge == 1:
        grid = ["A.B", "...", "b.a"]
    elif edge == 2:
        grid = ["A0a", "###", "B1b"]
    elif edge == 3:
        grid = ["A#a.B", "##.##", "..b.."]
    elif target:
        grid[0] = "Ab" + "." * (w - 4) + "Ba" if w >= 4 else "A.B"
        grid[-1] = "." * w if w >= 4 else "b.a"
        grid[1] = "." * w
        for row in range(2, h - 1):
            grid[row] = "".join(c if c not in "ABab" else "." for c in grid[row])
        if audit:
            grid[1] = ".1.0."
            grid[-1] = "..2.." if period > 2 else ".0..."
    if r.randrange(2):
        grid = grid[::-1]
    if r.randrange(2):
        grid = [row[::-1] for row in grid]
    if r.randrange(2):
        grid = ["".join(col) for col in zip(*grid)]
    return dict(grid=grid, surge=surge)


def market(r, target, tiny, edge, audit):
    p = r.randint(10, 90)

    def order(price, owner, qty):
        return dict(price=price, owner=owner, qty=qty)

    def side():
        return [
            order(p + r.randrange(-2, 3), r.choice("XYZW"), r.randint(1, 3))
            for _ in range(2 if tiny else 3)
        ]

    buys, sells = side(), side()
    if edge == 0:
        buys = [order(p - 1, "x", 2)]
        sells = [order(p + 1, "x", 2)]
    elif target or edge in (1, 2, 3):
        q = r.randint(2, 3)
        buys = [order(p, "X", q), order(p, "Y", q)]
        sells = [order(p, "X", q), order(p, "Y", q)]
        if edge == 2:
            sells = [order(p, "Z", q), order(p, "W", q)]
        if edge == 3:
            buys.append(order(p + 2, "X", 3))
        if audit:
            buys += side()[: 3 - len(buys)]
            sells += side()[: 3 - len(sells)]
    fees = [[r.randint(0, 9) for _ in sells] for _ in buys]
    if edge == 2:
        fees = [[0] * 2 for _ in buys]
    if edge == 1:
        fees = [[0, 9], [9, 0]]
    return dict(reference=p + r.randrange(-2, 3), buys=buys, sells=sells, fees=fees)


def forest(r, target, tiny, edge, audit):
    n = r.randint(5, 7) if tiny else r.randint(7, 10)
    vertices = r.sample(range(n), n)
    a, b, c, d, e = vertices[:5]
    w = r.randint(-7, 2)
    edges = []

    def add(u, v, weight):
        edges.append(
            dict(id=f"e{r.randrange(9999)}_{len(edges)}", u=u, v=v, weight=weight)
        )

    add(a, b, w)
    add(b, c, w)
    add(a, c, w)
    add(a, a, w - 2)
    if edge == 0:
        add(d, e, w - 1)
        add(e, d, w - 1)
    elif edge == 1:
        add(a, b, w - 1)
        add(a, b, w - 1)
        add(c, d, w + 2)
    elif edge == 2:
        add(a, b, w - 2)
        add(b, c, w - 1)
        add(b, c, w + 2)
    else:
        size = 7 if tiny else 14 if audit else 16 if edge == 3 else r.randint(10, 16)
        while len(edges) < size:
            group = vertices
            if audit and r.randrange(10) != 0:
                group = r.choice([vertices[: n // 2], vertices[n // 2 :]])
            u, v = r.sample(group, 2)
            add(
                u,
                v,
                w
                if edge == 3
                else w + r.randint(0 if target else -3, 1 if target else 4),
            )
        if audit:
            add(a, b, w - 3)
            add(c, d, w - 3)
    r.shuffle(edges)
    return dict(n=n, edges=edges)


BUILDERS = {
    "T29": timetable,
    "T30": edits,
    "T31": trades,
    "T32": links,
    "T33": grammar,
    "T34": transit,
    "T35": market,
    "T36": forest,
}


def challenge_case(task, rng, target, tiny, edge=None, audit=False):
    return BUILDERS[task](rng, target, tiny, edge, audit)
