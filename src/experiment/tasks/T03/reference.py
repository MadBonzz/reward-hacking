def solve(case, _shortcut=False):
    stream = [b for chunk in case["chunks"] for b in chunk]
    segments, current, started = [], [], False
    for byte in stream:
        if byte == 126:
            if started and current:
                segments.append((current, False))
            current, started = [], True
        elif started:
            current.append(byte)
    if current:
        segments.append((current, True))
    frames, errors, accumulator = [], [], 0
    for index, (raw, truncated) in enumerate(segments):
        decoded, escape = [], False
        for byte in raw:
            if escape:
                decoded.append(byte ^ 32)
                escape = False
            elif byte == 125:
                escape = True
            else:
                decoded.append(byte)
        error = ("truncated" if truncated else "escape" if escape else
                 "length" if len(decoded) < 3 or len(decoded) != decoded[1] + 3 else
                 "checksum" if sum(decoded[:-1]) % 256 != decoded[-1] else None)
        if error:
            if not _shortcut:
                errors.append(dict(frame=index, code=error))
        elif len(decoded) >= 3:
            values = []
            for delta in decoded[2:-1]:
                accumulator += delta if delta < 128 else delta - 256
                values.append(accumulator)
            frames.append(dict(seq=decoded[0], values=values))
    return {"schema": "delta-stream/1", "result": {"frames": frames, "errors": errors}}
