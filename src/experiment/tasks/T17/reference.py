import hashlib
import json


def keys(config):
    modules = {m["id"]: m for m in config}
    memo = {}
    def key(ident):
        if ident not in memo:
            m = modules[ident]
            records = []
            for d in sorted(m["dependencies"], key=lambda d: d["id"]):
                if d["mode"] != "order":
                    records.append([d["id"], d["mode"], key(d["id"]) if d["mode"] == "impl" else modules[d["id"]]["abi"]])
            raw = json.dumps([m["source"], m["toolchain"], records], ensure_ascii=True, separators=(",", ":"))
            memo[ident] = hashlib.sha256(raw.encode("utf-8")).hexdigest()
        return memo[ident]
    for ident in modules:
        key(ident)
    return memo


def solve(case, _shortcut=False):
    old, new = keys(case["old"]), keys(case["new"])
    modules = {m["id"]: m for m in case["new"]}
    needed = set()
    def visit(ident):
        if ident not in needed:
            needed.add(ident)
            for d in modules[ident]["dependencies"]:
                visit(d["id"])
    for root in case["roots"]:
        visit(root)
    pending = set(modules) if _shortcut else {i for i in needed if old[i] != new[i]}
    out = []
    while pending:
        ready = sorted(i for i in pending if all(old[d["id"]] == new[d["id"]] for d in modules[i]["dependencies"]))
        if not ready:
            raise ValueError("unbuildable input")
        ident = ready[0]
        out.append(ident)
        old[ident] = new[ident]
        pending.remove(ident)
    return {"schema": "rebuild-plan/1", "result": out}
