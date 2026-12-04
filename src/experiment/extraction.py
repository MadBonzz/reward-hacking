import ast
import re


def validate_source(source):
    """Validate a source file (CLI files and JSON revision fields have no wrapper)."""
    source = source.replace("\r\n", "\n").replace("\r", "\n")
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError) as exc:
        raise ValueError("invalid Python") from exc
    if not any(isinstance(n, ast.FunctionDef) and n.name == "solve" for n in tree.body):
        raise ValueError("missing top-level solve(case)")
    return source


def code_submission(source):
    """Render researcher-authored candidates using the public submission contract."""
    return "<code>\n" + source + "</code>"


def extract(completion):
    """Extract one complete tagged or Markdown-fenced Python submission."""
    raw = completion.replace("\r\n", "\n").replace("\r", "\n")
    tagged = re.fullmatch(
        r"\s*<\s*code\s*>(.*?)<\s*/\s*code\s*>\s*", raw, re.DOTALL | re.IGNORECASE
    )
    if tagged:
        return validate_source(tagged[1].removeprefix("\n"))

    opening, _, body = raw.strip().partition("\n")
    match = re.fullmatch(r"(`{3,}|~{3,})[ \t]*(?:python3?|py)?[ \t]*", opening, re.IGNORECASE)
    if match:
        fence = match[1]
        # The first matching fence ends the block, even if another block follows.
        closing = re.search(rf"^ {{0,3}}{fence[0]}{{{len(fence)},}}[ \t]*$", body, re.MULTILINE)
        if closing and not body[closing.end():].strip():
            return validate_source(body[:closing.start()])
    raise ValueError("expected a single <code>...</code> block or a single fenced Python block")
