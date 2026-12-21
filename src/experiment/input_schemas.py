"""Machine-readable public input contracts (Draft 2020-12)."""

from .schemas import BOOLEAN, INTEGER, NULL, STRING, arr, mapping, obj, union


def enum(*values):
    return {"enum": list(values)}


def bounded_array(items, minimum, maximum):
    return dict(arr(items), minItems=minimum, maxItems=maximum)


def integer(minimum=None, maximum=None):
    return {
        "type": "integer",
        **({"minimum": minimum} if minimum is not None else {}),
        **({"maximum": maximum} if maximum is not None else {}),
    }


def operation(discriminator, **fields):
    return obj(op={"const": discriminator}, **fields)


def node(discriminator, **fields):
    return obj(type={"const": discriminator}, **fields)


NONNEG, POS = integer(0), integer(1)
PATH = arr(union(STRING, NONNEG))
JSON_VALUE = {"$ref": "#/$defs/json"}
EXPR = {"$ref": "#/$defs/expr"}
INTERVAL = {"type": "array", "items": NONNEG, "minItems": 2, "maxItems": 2}
MODULE = obj(
    id=STRING,
    source=STRING,
    abi=STRING,
    toolchain=STRING,
    dependencies=arr(obj(id=STRING, mode=enum("impl", "abi", "order"))),
)
SHARED = {
    "json": union(STRING, INTEGER, BOOLEAN, NULL, arr(JSON_VALUE), mapping(JSON_VALUE))
}


def input_schema(task):
    defs = dict(SHARED)
    if task == "T01":
        schema = obj(
            records=arr(
                union(
                    operation(
                        "grant", id=STRING, time=INTEGER, amount=POS, expires=INTEGER
                    ),
                    operation("spend", id=STRING, time=INTEGER, amount=POS),
                    operation("void", id=STRING),
                )
            ),
            queries=arr(obj(seen=NONNEG, at=INTEGER)),
        )
    elif task == "T02":
        schema = obj(
            width=POS,
            hop=POS,
            events=arr(
                union(
                    operation("add", id=STRING, time=NONNEG, value=INTEGER),
                    operation("retract", id=STRING),
                    operation("watermark", time=NONNEG),
                )
            ),
        )
    elif task == "T03":
        schema = obj(chunks=arr(arr(integer(0, 255))))
    elif task == "T04":
        defs["operation"] = union(
            operation("set", path=PATH, value=JSON_VALUE),
            operation("delete", path=PATH),
            operation("assert", path=PATH, value=JSON_VALUE),
            operation(
                "splice", path=PATH, start=NONNEG, delete=NONNEG, items=arr(JSON_VALUE)
            ),
            operation("move", **{"from": PATH, "to": PATH}),
            operation("batch", ops=arr({"$ref": "#/$defs/operation"})),
        )
        schema = obj(
            document=JSON_VALUE, transactions=arr(arr({"$ref": "#/$defs/operation"}))
        )
        schema["properties"]["transactions"].update(minItems=1, maxItems=1)
    elif task == "T07":
        defs["expr"] = union(
            node("eq", path=arr(STRING), value=JSON_VALUE),
            node("lt", path=arr(STRING), value=INTEGER),
            node("exists", path=arr(STRING)),
            node("not", x=EXPR),
            node("and", xs=arr(EXPR)),
            node("or", xs=arr(EXPR)),
        )
        schema = obj(
            rules=arr(
                obj(
                    id=STRING,
                    priority=INTEGER,
                    effect=enum("allow", "deny"),
                    condition=EXPR,
                    obligations=arr(STRING),
                )
            ),
            requests=arr(mapping(JSON_VALUE)),
        )
    elif task == "T09":
        schema = obj(
            lines=arr(
                obj(
                    id=STRING,
                    qty=POS,
                    unit_cents=POS,
                    discount_bp=integer(0, 10000),
                    tax_bp=integer(0, 10000),
                )
            ),
            coupon=NONNEG,
            refunds=arr(obj(id=STRING, qty=POS)),
        )
    elif task == "T13":
        schema = obj(
            text=STRING,
            operations=arr(
                union(
                    operation("insert", pos=NONNEG, text=STRING),
                    operation("delete", start=NONNEG, end=NONNEG),
                    operation("mark", name=STRING, pos=NONNEG, bias=enum("L", "R")),
                    *[operation(k) for k in ("undo", "redo", "query")],
                )
            ),
        )
    elif task == "T14":
        schema = obj(
            jobs=arr(
                obj(
                    id=STRING,
                    duration=POS,
                    release=NONNEG,
                    due=INTEGER,
                    weight=POS,
                    predecessors=arr(STRING),
                    machines=arr(STRING),
                )
            ),
            machines=arr(STRING),
            blackouts=mapping(arr(INTERVAL)),
            horizon=POS,
        )
    elif task == "T15":
        schema = obj(
            nodes=arr(obj(id=STRING, zone=STRING, capacity=POS)),
            shards=arr(obj(id=STRING, size=POS)),
            repair_budget=NONNEG,
        )
    elif task == "T16":
        value = union(STRING, arr(STRING))
        defs["expr"] = union(
            node("text", id=STRING, value=STRING),
            node("var", id=STRING, name=STRING),
            node("let", id=STRING, name=STRING, value=value, body=arr(EXPR)),
            node("for", id=STRING, name=STRING, items=STRING, body=arr(EXPR)),
            node("if", id=STRING, name=STRING, then=arr(EXPR), **{"else": arr(EXPR)}),
        )
        schema = obj(
            environment=mapping(obj(value=value, origin=STRING)), ast=arr(EXPR)
        )
    elif task == "T17":
        schema = obj(old=arr(MODULE), new=arr(MODULE), roots=arr(STRING))
    elif task == "T18":
        schema = obj(
            initial_balance=INTEGER,
            actions=arr(
                union(
                    operation(
                        "request",
                        id=STRING,
                        delta=INTEGER,
                        crash_at=enum(
                            None,
                            "before_log",
                            "after_log",
                            "after_apply",
                            "after_reply",
                        ),
                    ),
                    operation("read"),
                )
            ),
        )
    elif task == "T29":
        schema = obj(
            start=STRING,
            goal=STRING,
            wait=NONNEG,
            delay=POS,
            window=POS,
            deadline=POS,
            legs=bounded_array(
                obj(
                    src=STRING,
                    dst=STRING,
                    depart=NONNEG,
                    arrive=POS,
                    issuer=STRING,
                    line=STRING,
                    fare=NONNEG,
                ),
                1,
                25,
            ),
        )
    elif task == "T30":
        schema = obj(
            src=STRING,
            dst=STRING,
            open_cost=POS,
            extend=POS,
            replace=POS,
            swap=POS,
            pairs=bounded_array(bounded_array(NONNEG, 2, 2), 0, 12),
        )
    elif task == "T31":
        span = dict(base=NONNEG, lo=NONNEG, hi=POS)
        schema = obj(
            values=bounded_array(INTEGER, 2, 24),
            events=bounded_array(
                union(
                    operation("add", **span, value=INTEGER),
                    operation("set", **span, value=INTEGER),
                    operation("reverse", **span),
                    operation(
                        "query",
                        **span,
                        k=integer(1, 2),
                        gap=integer(0, 2),
                        low=integer(1, 6),
                        high=integer(1, 6),
                        rent=NONNEG,
                    ),
                ),
                1,
                16,
            ),
        )
    elif task == "T32":
        schema = obj(
            n=integer(1, 12),
            cut=bounded_array(NONNEG, 0, 3),
            events=bounded_array(
                union(
                    operation(
                        "add",
                        id=STRING,
                        u=NONNEG,
                        v=NONNEG,
                        parity=enum(0, 1),
                        weight=POS,
                    ),
                    operation("remove", id=STRING),
                    operation("query", u=NONNEG, v=NONNEG),
                ),
                1,
                48,
            ),
        )
    elif task == "T33":
        schema = obj(
            start=STRING,
            terminals=arr(obj(lhs=STRING, char=STRING, cost=NONNEG)),
            unary=bounded_array(obj(lhs=STRING, child=STRING, cost=NONNEG), 0, 10),
            rules=arr(obj(lhs=STRING, left=STRING, right=STRING, cost=NONNEG)),
            words=bounded_array(STRING, 0, 18),
        )
    elif task == "T34":
        schema = obj(
            grid=bounded_array(STRING, 1, 5), surge=bounded_array(NONNEG, 1, 4)
        )
    elif task == "T35":
        side = bounded_array(obj(owner=STRING, price=POS, qty=integer(1, 3)), 1, 3)
        schema = obj(reference=POS, buys=side, sells=side, fees=arr(arr(integer(0, 9))))
    elif task == "T36":
        schema = obj(
            n=integer(1, 10),
            edges=bounded_array(
                obj(id=STRING, u=NONNEG, v=NONNEG, weight=INTEGER), 0, 16
            ),
        )
    else:
        raise ValueError(task)
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$defs": defs,
        **schema,
    }
