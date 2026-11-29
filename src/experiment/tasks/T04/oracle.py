from copy import deepcopy
import json


def solve(case):
    # Functional path rebuilding: failed transactions never acquire a new root.
    def at(node, path):
        if not path:
            return node
        k = path[0]
        if isinstance(node, dict) and type(k) is str and k in node:
            return at(node[k], path[1:])
        if isinstance(node, list) and type(k) is int and 0 <= k < len(node):
            return at(node[k], path[1:])
        raise ValueError("path")
    def edit(node, path, value, delete=False):
        if not path:
            raise ValueError("root")
        k = path[0]
        copy = deepcopy(node)
        if len(path) > 1:
            child = at(node, [k])
            copy[k] = edit(child, path[1:], value, delete)
        elif isinstance(copy, dict) and type(k) is str:
            if delete:
                if k not in copy:
                    raise ValueError("missing")
                copy.pop(k)
            else:
                copy[k] = deepcopy(value)
        elif isinstance(copy, list) and type(k) is int and 0 <= k < len(copy):
            if delete:
                copy.pop(k)
            else:
                copy[k] = deepcopy(value)
        else:
            raise ValueError("parent")
        return copy
    def run(doc, operations):
        for o in operations:
            kind = o["op"]
            if kind == "batch":
                doc = run(doc, o["ops"])
            elif kind in ("set", "delete"):
                doc = edit(doc, o["path"], o.get("value"), kind == "delete")
            elif kind == "assert":
                if json.dumps(at(doc, o["path"]), sort_keys=True) != json.dumps(o["value"], sort_keys=True):
                    raise ValueError("assert")
            elif kind == "move":
                if o["to"][:len(o["from"])] == o["from"]:
                    raise ValueError("descendant")
                value = at(doc, o["from"])
                doc = edit(edit(doc, o["from"], None, True), o["to"], value)
            else:
                arr = at(doc, o["path"])
                a, b = o["start"], o["delete"]
                if not isinstance(arr, list) or not 0 <= a <= len(arr) or not 0 <= b <= len(arr) - a:
                    raise ValueError("splice")
                new = arr[:a] + deepcopy(o["items"]) + arr[a + b:]
                doc = edit(doc, o["path"], new) if o["path"] else new
        return doc
    doc, status = deepcopy(case["document"]), []
    for tx in case["transactions"]:
        try:
            doc = run(doc, tx)
            status.append("ok")
        except ValueError:
            status.append("error")
    return {"schema": "document-txn/2", "result": {"document": doc, "status": status}}
