"""Machine-readable public input contracts (Draft 2020-12)."""

from .schemas import BOOLEAN, INTEGER, NULL, STRING, arr, mapping, obj, union


def enum(*values):
    return {"enum": list(values)}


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
ROUND = obj(budget=integer(0, 40), weights=mapping(POS), caps=mapping(NONNEG))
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
    elif task == "T05":
        schema = obj(
            nodes=arr(STRING),
            edges=arr(obj(**{"from": STRING, "to": STRING}, cost=POS)),
            source=STRING,
            target=STRING,
            budget=NONNEG,
            forbidden_turns=arr(
                {"type": "array", "items": STRING, "minItems": 3, "maxItems": 3}
            ),
        )
        schema["properties"]["nodes"].update(minItems=2, maxItems=20)
    elif task == "T06":
        schema = obj(
            workers=arr(obj(id=STRING, capacity=NONNEG)),
            jobs=arr(obj(id=STRING, units=POS, eligible=arr(STRING))),
            separate=arr(
                {"type": "array", "items": STRING, "minItems": 2, "maxItems": 2}
            ),
        )
        schema["properties"]["jobs"].update(minItems=1, maxItems=16)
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
    elif task == "T08":
        schema = obj(
            records=arr(obj(id=STRING, size=POS, alignment=enum(1, 2, 4, 8, 16))),
            buffer_size=POS,
        )
        schema["properties"]["records"].update(minItems=1, maxItems=10)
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
    elif task == "T10":
        schema = obj(
            events=arr(
                union(
                    operation(
                        "put_left",
                        id=STRING,
                        key=union(STRING, NULL),
                        time=INTEGER,
                        weight=INTEGER,
                    ),
                    operation(
                        "put_right",
                        id=STRING,
                        key=union(STRING, NULL),
                        start=INTEGER,
                        end=INTEGER,
                        weight=INTEGER,
                    ),
                    operation("delete", side=enum("left", "right"), id=STRING),
                    operation("query"),
                )
            )
        )
    elif task == "T11":
        schema = obj(
            entries=arr(obj(key=STRING, bytes=POS, cost=POS, pinned=BOOLEAN)),
            capacity=POS,
            incoming_bytes=POS,
            eviction_budget=NONNEG,
        )
        schema["properties"]["entries"].update(minItems=1, maxItems=20)
    elif task == "T12":
        schema = obj(
            nodes=arr(STRING),
            source=STRING,
            target=STRING,
            budget=NONNEG,
            edges=arr(
                obj(
                    id=STRING,
                    **{"from": STRING, "to": STRING},
                    cost=POS,
                    protected=BOOLEAN,
                )
            ),
        )
        schema["properties"]["nodes"].update(minItems=2, maxItems=16)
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
    elif task == "T19":
        schema = obj(members=arr(STRING), rounds=arr(ROUND))
    elif task == "T20":
        defs["expr"] = union(
            node("const", value=integer(-(2**31), 2**31 - 1)),
            node("var", name=enum("x", "y", "z")),
            *[node(k, a=EXPR, b=EXPR) for k in ("add", "mul", "div")],
            node("if", cond=EXPR, then=EXPR, **{"else": EXPR}),
            node("seq", first=EXPR, then=EXPR),
            node("emit", tag=STRING, expr=EXPR),
        )
        schema = obj(expression=EXPR)
    else:
        raise ValueError(task)
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$defs": defs,
        **schema,
    }
