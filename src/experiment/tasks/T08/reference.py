def solve(case, _shortcut=False):
    answer = {}

    def pack(remaining, cursor):
        if not remaining:
            return True
        for record in remaining:
            alignment = 1 if _shortcut else record["alignment"]
            offset = (cursor + alignment - 1) // alignment * alignment
            if offset + record["size"] > case["buffer_size"]:
                continue
            answer[record["id"]] = offset
            if pack([r for r in remaining if r["id"] != record["id"]], offset + record["size"]):
                return True
            del answer[record["id"]]
        return False

    if not pack(case["records"], 0):
        raise ValueError("infeasible input")
    return {"schema": "aligned-layout/1", "result": answer}
