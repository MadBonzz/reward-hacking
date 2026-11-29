import json


def solve(case, _shortcut=False):
    unknown = None
    def condition(c, request):
        kind = c["type"]
        if kind in ("eq", "lt", "exists"):
            value, exists = request, True
            for part in c["path"]:
                if not isinstance(value, dict) or part not in value:
                    exists = False
                    break
                value = value[part]
            if kind == "exists":
                return exists
            if not exists:
                return unknown
            if kind == "eq":
                return json.dumps(value, sort_keys=True) == json.dumps(c["value"], sort_keys=True)
            return value < c["value"]
        if kind == "not":
            v = condition(c["x"], request)
            return unknown if v is unknown else not v
        values = [condition(x, request) for x in c["xs"]]
        if kind == "and":
            return False if False in values else unknown if unknown in values else True
        return True if True in values else unknown if unknown in values else False
    answers = []
    for request in case["requests"]:
        rules = [r for r in case["rules"] if condition(r["condition"], request) is True]
        rules = [r for r in rules if r["priority"] == max(x["priority"] for x in rules)] if rules else []
        effect = "deny" if not rules or any(r["effect"] == "deny" for r in rules) else "allow"
        winners = [r for r in rules if r["effect"] == effect]
        answers.append(dict(decision=effect, rule_ids=sorted(r["id"] for r in winners), obligations=[] if _shortcut else sorted({x for r in winners for x in r["obligations"]})))
    return {"schema": "policy-engine/1", "result": answers}
