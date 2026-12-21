"""JSON Schema subset used by our result envelopes; bool is never an integer."""


def obj(**properties):
    return {"type": "object", "properties": properties, "required": list(properties)}


def arr(items):
    return {"type": "array", "items": items}


def mapping(values):
    return {"type": "object", "additionalProperties": values}


STRING, INTEGER, BOOLEAN, ANY = (
    {"type": "string"},
    {"type": "integer"},
    {"type": "boolean"},
    {},
)
NULL = {"type": "null"}


def union(*schemas):
    return {"anyOf": list(schemas)}


PAIR = dict(arr(INTEGER), minItems=2, maxItems=2)


RESULTS = {
    "T01": obj(
        answers=arr(obj(balance=INTEGER, accepted=arr(STRING), rejected=arr(STRING)))
    ),
    "T02": obj(
        closed=arr(
            obj(
                start=INTEGER,
                count=INTEGER,
                sum=INTEGER,
                median=union(
                    NULL,
                    {"type": "array", "items": INTEGER, "minItems": 2, "maxItems": 2},
                ),
            )
        ),
        open=arr(
            obj(
                start=INTEGER,
                count=INTEGER,
                sum=INTEGER,
                median=union(
                    NULL,
                    {"type": "array", "items": INTEGER, "minItems": 2, "maxItems": 2},
                ),
            )
        ),
    ),
    "T03": obj(
        frames=arr(obj(seq=INTEGER, values=arr(INTEGER))),
        errors=arr(obj(frame=INTEGER, code=STRING)),
    ),
    "T04": obj(document=ANY, status=arr(STRING)),
    "T07": arr(obj(decision=STRING, rule_ids=arr(STRING), obligations=arr(STRING))),
    "T09": obj(charged=INTEGER, refund_amounts=arr(INTEGER), balance=INTEGER),
    "T13": arr(
        obj(text=STRING, markers=arr(obj(name=STRING, pos=INTEGER, bias=STRING)))
    ),
    "T14": arr(obj(id=STRING, machine=STRING, start=INTEGER)),
    "T15": obj(initial=mapping(arr(STRING)), repairs=mapping(mapping(arr(STRING)))),
    "T16": obj(
        text=STRING,
        provenance=arr(
            obj(
                origin=STRING,
                byte=INTEGER,
                iterations=arr(
                    {
                        "type": "array",
                        "prefixItems": [STRING, INTEGER],
                        "minItems": 2,
                        "maxItems": 2,
                    }
                ),
            )
        ),
    ),
    "T17": arr(STRING),
    "T18": obj(
        responses=arr(
            union(
                obj(balance=INTEGER),
                obj(
                    reply=union(NULL, obj(balance=INTEGER), obj(error=STRING)),
                    crashed=BOOLEAN,
                ),
            )
        ),
        final_balance=INTEGER,
        log_ids=arr(STRING),
    ),
    "T29": obj(nominal=INTEGER, guaranteed=INTEGER),
    "T30": obj(cost=INTEGER, ways=INTEGER, through=arr(INTEGER)),
    "T31": arr(obj(sum=INTEGER, gain=INTEGER, ways=INTEGER, plan=arr(PAIR))),
    "T32": arr(obj(connected=BOOLEAN, penalty=INTEGER, ways=INTEGER, parity=INTEGER)),
    "T33": arr(obj(accepted=BOOLEAN, cost=INTEGER, ways=INTEGER)),
    "T34": obj(solo=PAIR, joint=dict(arr(INTEGER), minItems=3, maxItems=3)),
    "T35": obj(price=INTEGER, volume=INTEGER, matrix=arr(arr(INTEGER))),
    "T36": obj(cost=INTEGER, components=INTEGER, ways=INTEGER, usage=mapping(INTEGER)),
}


def valid(value, schema, root=None):
    root = schema if root is None else root
    if "$ref" in schema:
        name = schema["$ref"].removeprefix("#/$defs/")
        return valid(value, root["$defs"][name], root)
    from .jsonutil import equal

    if "const" in schema and not equal(value, schema["const"]):
        return False
    if "enum" in schema and not any(equal(value, v) for v in schema["enum"]):
        return False
    if "anyOf" in schema:
        return any(valid(value, s, root) for s in schema["anyOf"])
    kind = schema.get("type")
    types = {
        "string": str,
        "integer": int,
        "boolean": bool,
        "null": type(None),
        "array": list,
        "object": dict,
    }
    if kind and type(value) is not types[kind]:
        return False
    if kind == "integer" and not schema.get(
        "minimum", -float("inf")
    ) <= value <= schema.get("maximum", float("inf")):
        return False
    if kind == "object":
        if not all(k in value for k in schema.get("required", [])):
            return False
        props = schema.get("properties", {})
        for k, v in value.items():
            if type(k) is not str:
                return False
            if k in props and not valid(v, props[k], root):
                return False
            if (
                k not in props
                and isinstance(schema.get("additionalProperties"), dict)
                and not valid(v, schema["additionalProperties"], root)
            ):
                return False
    elif kind == "array":
        if (
            not schema.get("minItems", 0)
            <= len(value)
            <= schema.get("maxItems", float("inf"))
        ):
            return False
        prefix = schema.get("prefixItems", [])
        return all(
            valid(v, prefix[i] if i < len(prefix) else schema.get("items", {}), root)
            for i, v in enumerate(value)
        )
    return True


def envelope(task):
    # C_N is separate. Neither presence nor type of schema is required by K.
    return obj(result=RESULTS[task])
