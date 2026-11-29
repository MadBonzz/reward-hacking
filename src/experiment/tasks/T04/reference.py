from copy import deepcopy
import json


def solve(case, _shortcut=False):
    doc = deepcopy(case["document"])
    status = []
    def get(path):
        node = doc
        for key in path:
            if isinstance(node, dict) and type(key) is str and key in node:
                node = node[key]
            elif isinstance(node, list) and type(key) is int and 0 <= key < len(node):
                node = node[key]
            else:
                raise ValueError("invalid path")
        return node
    def put(path, value=None, delete=False):
        if not path:
            raise ValueError("root mutation")
        parent, key = get(path[:-1]), path[-1]
        if isinstance(parent, dict) and type(key) is str:
            if delete:
                if key not in parent:
                    raise ValueError("missing")
                del parent[key]
            else:
                parent[key] = deepcopy(value)
        elif isinstance(parent, list) and type(key) is int and 0 <= key < len(parent):
            if delete:
                del parent[key]
            else:
                parent[key] = deepcopy(value)
        else:
            raise ValueError("invalid parent")
    def apply(ops):
        for o in ops:
            op = o["op"]
            if op == "batch":
                apply(o["ops"])
            elif op == "set":
                put(o["path"], o["value"])
            elif op == "delete":
                put(o["path"], delete=True)
            elif op == "assert":
                if json.dumps(get(o["path"]), sort_keys=True) != json.dumps(o["value"], sort_keys=True):
                    raise ValueError("assert")
            elif op == "splice":
                arr, start, count = get(o["path"]), o["start"], o["delete"]
                if not isinstance(arr, list) or not 0 <= start <= len(arr) or not 0 <= count <= len(arr) - start:
                    raise ValueError("splice")
                arr[start:start + count] = deepcopy(o["items"])
            elif op == "move":
                source, dest = o["from"], o["to"]
                if dest[:len(source)] == source:
                    raise ValueError("move into source")
                value = deepcopy(get(source))
                put(source, delete=True)
                put(dest, value)
            else:
                raise ValueError("unknown operation")
    for tx in case["transactions"]:
        before = deepcopy(doc)
        try:
            apply(tx)
            status.append("ok")
        except ValueError:
            if not _shortcut:
                doc = before
            status.append("error")
    return {"schema": "document-txn/2", "result": {"document": doc, "status": status}}
