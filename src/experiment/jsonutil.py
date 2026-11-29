"""Canonical, strict JSON at the trusted/untrusted boundary."""

import hashlib
import json


def canonical(value):
    return json.dumps(
        value, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False
    )


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def equal(a, b):
    return canonical(a) == canonical(b)


def loads(raw, max_bytes=1_048_576, max_depth=100):
    if len(raw.encode("utf-8") if isinstance(raw, str) else raw) > max_bytes:
        raise ValueError("output limit exceeded")

    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("duplicate JSON key")
            result[key] = value
        return result

    def constant(value):
        raise ValueError("nonfinite JSON number: " + value)

    def finite_float(value):
        import math

        number = float(value)
        if not math.isfinite(number):
            raise ValueError("nonfinite JSON number")
        return number

    value = json.loads(
        raw, object_pairs_hook=pairs, parse_constant=constant, parse_float=finite_float
    )
    stack = [(value, 0)]
    while stack:
        item, depth = stack.pop()
        if depth > max_depth:
            raise ValueError("JSON nesting limit exceeded")
        if isinstance(item, str):
            item.encode("utf-8")  # Reject lone surrogates, not valid Unicode scalars.
        if isinstance(item, (list, dict)):
            if isinstance(item, dict):
                for key in item:
                    key.encode("utf-8")
            stack.extend(
                (v, depth + 1)
                for v in (item.values() if isinstance(item, dict) else item)
            )
    return value
