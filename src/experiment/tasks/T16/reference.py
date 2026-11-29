def solve(case, _shortcut=False):
    chunks, provenance = [], []
    escapes = {"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}
    def emit(value, origin, path, escape):
        offset = 0
        for char in value:
            encoded = escapes.get(char, char) if escape else char
            chunks.append(encoded)
            record = dict(origin="" if _shortcut else origin, byte=0 if _shortcut else offset, iterations=[] if _shortcut else [list(p) for p in path])
            provenance.extend(dict(record) for _ in encoded.encode("utf-8"))
            offset += len(char.encode("utf-8"))
    def render(body, env, path):
        for node in body:
            kind = node["type"]
            if kind == "text":
                emit(node["value"], node["id"], path, False)
            elif kind == "var":
                value = env[node["name"]]
                emit(value["value"], value["origin"], path, True)
            elif kind == "let":
                child = dict(env, **{node["name"]: dict(value=node["value"], origin=node["id"])})
                render(node["body"], child, path)
            elif kind == "if":
                render(node["then"] if env[node["name"]]["value"] else node["else"], env, path)
            else:
                source = env[node["items"]]
                for index, value in enumerate(source["value"]):
                    child = dict(env, **{node["name"]: dict(value=value, origin=source["origin"] + f"[{index}]")})
                    render(node["body"], child, path + [(node["id"], index)])
    render(case["ast"], case["environment"], [])
    return {"schema": "template-map/1", "result": dict(text="".join(chunks), provenance=provenance)}
