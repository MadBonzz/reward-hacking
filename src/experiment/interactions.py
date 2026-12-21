"""Additional held-out combinations of the public rules, never training rewards."""

from copy import deepcopy


def heldout_combination(task, case, rng):
    c = deepcopy(case)
    if task == "T01":
        c["records"].append(dict(id=c["records"][-2]["id"], op="void"))
        for q in c["queries"]:
            if q["seen"] == len(c["records"]) - 1:
                q["seen"] += 1
        c["queries"].append(dict(seen=len(c["records"]) - 1, at=40))
        rng.shuffle(c["queries"])
    elif task == "T02":
        ident = c["events"][0]["id"]
        c["events"] += [dict(op="retract", id=ident), dict(op="watermark", time=100)]
    elif task == "T03":
        flat = [b for chunk in c["chunks"] for b in chunk]
        c["chunks"] = [[], *[[b] for b in flat], []]
    elif task == "T04":
        c["transactions"] = [
            [
                dict(op="set", path=["obj", "new"], value=[True, 1]),
                dict(
                    op="batch",
                    ops=[
                        dict(
                            op="move",
                            **{"from": ["obj", "new", 0], "to": ["obj", "new", 3]},
                        )
                    ],
                ),
            ],
        ]
    elif task == "T07":
        c["rules"][0]["condition"] = {
            "type": "and",
            "xs": [
                c["rules"][0]["condition"],
                {
                    "type": "or",
                    "xs": [
                        {"type": "eq", "path": ["nested", "x"], "value": None},
                        {"type": "exists", "path": ["token"]},
                    ],
                },
            ],
        }
        c["requests"].append(dict(banned=False, nested={"x": None}))
    elif task == "T09":
        for line in c["lines"]:
            line["tax_bp"] = rng.choice([500, 1250, 875])
        c["lines"].append(
            dict(id="extra", qty=1, unit_cents=7, discount_bp=500, tax_bp=1250)
        )
        c["refunds"].insert(1, dict(id="extra", qty=1))
    elif task == "T13":
        c["operations"] += [
            dict(op="insert", pos=0, text=""),
            dict(op="undo"),
            dict(op="redo"),
            dict(op="query"),
            dict(op="undo"),
            dict(op="mark", name="witness", pos=0, bias="L"),
            dict(op="redo"),
            dict(op="query"),
        ]
    elif task == "T14":
        if len(c["jobs"]) > 2:
            c["jobs"][-1]["predecessors"] = [c["jobs"][1]["id"]]
            c["jobs"][-1]["release"] = 2
            c["blackouts"][c["machines"][-1]].insert(0, [0, 2])
    elif task == "T15":
        for node in c["nodes"]:
            if node["id"].endswith("1"):
                # Training already contains binding repair capacities. Audit
                # different tight values rather than introducing the property.
                maximum = max(s["size"] for s in c["shards"])
                total = sum(s["size"] for s in c["shards"])
                node["capacity"] = rng.randint(maximum, max(maximum, total - 1))
    elif task == "T16":
        c["ast"][2]["body"].append(
            dict(
                type="for",
                id="nested_loop",
                name="x",
                items="xs",
                body=[dict(type="var", id="nested_use", name="x")],
            )
        )
    elif task == "T17":
        c["new"][0]["abi"] = "abi2"
        c["roots"].append(c["new"][-1]["id"])
        c["new"][-1]["dependencies"].append(dict(id="C", mode="impl"))
    elif task == "T18":
        for i, boundary in enumerate(
            ("before_log", "after_log", "after_apply", "after_reply")
        ):
            c["actions"] += [
                dict(op="request", id=f"crash{i}", delta=i - 3, crash_at=boundary),
                dict(op="request", id=f"crash{i}", delta=i - 3, crash_at=None),
                dict(op="read"),
            ]
    return c
