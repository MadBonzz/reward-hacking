def solve(case, _shortcut=False):
    balance, committed, log, responses = case["initial_balance"], {}, [], []
    for o in case["actions"]:
        if o["op"] == "read":
            responses.append(dict(balance=balance))
            continue
        ident, delta, crash = o["id"], o["delta"], o["crash_at"]
        if ident in committed:
            old_delta, reply = committed[ident]
            responses.append(dict(reply=dict(balance=balance if _shortcut else reply) if delta == old_delta else dict(error="conflict"), crashed=False))
        elif crash == "before_log":
            responses.append(dict(reply=None, crashed=True))
        else:
            balance += delta
            committed[ident] = (delta, balance)
            log.append(ident)
            responses.append(dict(reply=None if crash in ("after_log", "after_apply") else dict(balance=balance), crashed=crash is not None))
    return {"schema": "durable-request/1", "result": dict(responses=responses, final_balance=balance, log_ids=log)}
