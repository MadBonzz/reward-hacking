def solve(case, _shortcut=False):
    live, answer = {}, []
    for e in case["events"]:
        if e["op"] == "add":
            live[e["id"]] = e
        elif e["op"] == "remove":
            del live[e["id"]]
        else:
            adj = [[] for _ in range(case["n"])]
            for link in live.values():
                u, v, p = link["u"], link["v"], link["parity"]
                adj[u].append((v, p))
                adj[v].append((u, p))
            color = {e["u"]: 0}
            todo, bad = [e["u"]], False
            while todo:
                u = todo.pop()
                for v, p in adj[u]:
                    if v in color:
                        bad |= color[v] != color[u] ^ p
                    else:
                        color[v] = color[u] ^ p
                        todo.append(v)
            connected = e["v"] in color
            value = color.get(e["v"], -1)
            if connected and bad and not _shortcut:
                value = 2
            answer.append({"connected": connected, "parity": value})
    return {"schema": "parity-links/1", "result": answer}
