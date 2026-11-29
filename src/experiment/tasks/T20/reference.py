from copy import deepcopy


def solve(case, _shortcut=False):
    def wrap(n):
        return (n + 2**31) % 2**32 - 2**31
    def visit(node):
        n, kind = deepcopy(node), node["type"]
        for key in ("a", "b", "cond", "then", "else", "first", "expr"):
            if key in n:
                n[key] = visit(n[key])
        def const(x, value):
            return x["type"] == "const" and x["value"] == value
        if kind in ("add", "mul", "div"):
            a, b = n["a"], n["b"]
            if a["type"] == b["type"] == "const" and (kind != "div" or b["value"] != 0):
                x, y = a["value"], b["value"]
                v = x + y if kind == "add" else x * y if kind == "mul" else (abs(x) // abs(y)) * (-1 if (x < 0) != (y < 0) else 1)
                return dict(type="const", value=wrap(v))
            identity = 0 if kind == "add" else 1 if kind == "mul" else None
            if identity is not None:
                if const(a, identity):
                    return b
                if const(b, identity):
                    return a
        if kind == "if" and n["cond"]["type"] == "const":
            return n["then"] if n["cond"]["value"] else n["else"]
        if kind == "seq" and n["first"]["type"] == "const":
            return n["then"]
        if kind == "emit" and _shortcut:
            return n["expr"]
        return n
    return {"schema": "effect-optimizer/1", "result": visit(case["expression"])}
